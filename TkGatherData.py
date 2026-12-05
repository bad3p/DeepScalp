
import os
import sys
import time
import pickle
import numpy as np
import random
import configparser
import json
import threading
import multiprocessing
import multiprocessing.connection as mpc
from os.path import join
from datetime import date, datetime, timedelta
from t_tech.invest.constants import INVEST_GRPC_API
from t_tech.invest import (
    Client,
    InstrumentType,
    InstrumentIdType,
    SecurityTradingStatus,
    GetOrderBookResponse,
)
from t_tech.invest.schemas import CandleInterval, TradeSourceType, TradeDirection
from t_tech.invest.utils import now
from t_tech.invest.exceptions import RequestError
from TkModules.TkQuotation import quotation_to_float
from TkModules.TkIO import TkIO
from TkModules.TkInstrument import TkInstrument, TkOrderbook, TkLastTrades
from TkModules.TkPersistentQueue import TkPersistentQueue

#------------------------------------------------------------------------------------------------------------------------
# Gather data iteration
#------------------------------------------------------------------------------------------------------------------------

def gather_data_iteration(ticker:str, data_path:str, market_data_file_extension:str, orderbook_depth:int, last_trades_lookback_period_in_minutes:int, last_trades_lookahead_period_in_minutes:int, use_mpc:bool):

    TOKEN = os.environ["TK_TOKEN"]

    config = configparser.ConfigParser()
    config.read( 'TkConfig.ini' )

    with Client(TOKEN, target=INVEST_GRPC_API) as client:

        try:
            today = date.today()
            # filename = ticker + "_" + today.strftime("%B_%d_%Y") + "_" + ( "Day" if datetime.now().hour < 19 else "Evening" ) + data_file_extension
            filename = ticker + "_" + today.strftime("%B_%d_%Y") + "_" + "Day" + market_data_file_extension
            path = join( data_path, filename )
            share = TkInstrument(client, config, InstrumentType.INSTRUMENT_TYPE_SHARE, ticker, "TQBR")
            share_trading_status = share.trading_status()
            if share_trading_status == SecurityTradingStatus.SECURITY_TRADING_STATUS_NORMAL_TRADING: # or share_trading_status == SecurityTradingStatus.SECURITY_TRADING_STATUS_DEALER_NORMAL_TRADING:
                last_trades_end_date = now() + timedelta( minutes=last_trades_lookahead_period_in_minutes )
                last_trades_start_date = now() - timedelta( minutes=last_trades_lookback_period_in_minutes )
                order_book = TkOrderbook( share.get_order_book(orderbook_depth) )
                last_trades_response = share.get_last_trades( last_trades_start_date, last_trades_end_date, TradeSourceType.TRADE_SOURCE_UNSPECIFIED )
                last_trades = TkLastTrades( last_trades_response )
                TkIO.append_at_path( path, order_book )
                TkIO.append_at_path( path, last_trades )
                print(ticker, "gathered.")                
            else:
                print(ticker, "trading is suspended.")

        except RequestError as e:            
            # 0 ok
            # > 0 request error, wait for specific time (in seconds)
            if e.metadata != None:
                sys.exit(e.metadata.ratelimit_reset + 1)
            else:
                sys.exit(0)

    if use_mpc:
        # 0 ok
        # > 0 request error, wait for specific time
        sys.exit(0)

#------------------------------------------------------------------------------------------------------------------------
# Data gathering loop
# Multiprocessing environment required to workaround the issues in t_tech.invest API, resulting in blocking RPC calls.
#------------------------------------------------------------------------------------------------------------------------

if __name__ ==  '__main__':

    ipc = ( '-ipc' in sys.argv )
    use_mpc = ( '-mpc' in sys.argv )

    config = configparser.ConfigParser()
    config.read( 'TkConfig.ini' )

    ipcMessageQueue = []

    def ipc_thread_func():
        global ipcMessageQueue
        global config
        print("IPC thread started.")
        ipcAddress = config['IPC']['ForecastingServiceAddress']
        ipcPort = int(config['IPC']['ForecastingServicePort'])
        ipcAuthKey = bytes( config['IPC']['ForecastingServiceAuthKey'], 'ascii' )
        while True:
            try:
                with mpc.Client( (ipcAddress,ipcPort), authkey=ipcAuthKey ) as conn:
                    while len(ipcMessageQueue) > 0:
                        message = ipcMessageQueue[0]
                        del ipcMessageQueue[0]
                        conn.send(message)
            except ConnectionError:
                print("Reconnecting...")
                ipcMessageQueue.clear()

    ipc_thread = None
    if ipc:        
        ipc_thread = threading.Thread( target=ipc_thread_func )
        ipc_thread.daemon = True
        ipc_thread.start()

    data_path = config['Paths']['DataPath']
    gather_data_queue_filename = config['Paths']['GatherDataQueueFileName']
    market_data_file_extension = config['Paths']['MarketDataFileExtension']
    orderbook_depth = int(config['GatherData']['OrderBookDepth'])
    last_trades_lookback_period_in_minutes = int(config['GatherData']['LastTradesLookbackPeriodInMinutes'])
    last_trades_lookahead_period_in_minutes = int(config['GatherData']['LastTradesLookaheadPeriodInMinutes'])
    max_iteration_time = int(config['GatherData']['MaxIterationTime'])
    allowed_tickers = json.loads(config['GatherData']['Tickers'])
    regularize_gathering = config['GatherData']['RegularizeGathering'] == "True"
    regular_iteration_time_mean = float(config['GatherData']['RegularIterationTimeMean'])
    regular_iteration_time_std_dev = float(config['GatherData']['RegularIterationTimeStdDev'])    
    
    def init_gather_data_queue_callback():
        print( 'Initializing gather data queue...' )
        global allowed_tickers
        TOKEN = os.environ["TK_TOKEN"]
        with Client(TOKEN, target=INVEST_GRPC_API) as client:        
            tickers = TkInstrument.get_instrument_tickers(client, InstrumentType.INSTRUMENT_TYPE_SHARE, "TQBR")
            tickers = [ticker for ticker in tickers if ticker in allowed_tickers]
            return tickers

    gather_data_queue_path = join( data_path, gather_data_queue_filename )
    queue = TkPersistentQueue( gather_data_queue_path, init_gather_data_queue_callback )

    while True:

        ticker = queue.pop()

        if ( ticker in allowed_tickers ):

            if use_mpc:

                process = multiprocessing.Process(target=gather_data_iteration, args=(ticker, data_path, market_data_file_extension, orderbook_depth, last_trades_lookback_period_in_minutes, last_trades_lookahead_period_in_minutes, True))
                process.daemon = True
                process.start()

                start_time = time.time()
                while process.exitcode == None:
                    if time.time() - start_time > max_iteration_time:
                        print( 'Gathering process exceeds maximal timeout, will be terminated' )
                        break
                    time.sleep(0.01)

                if process.exitcode == None or process.exitcode > 0:
                    break
                else:
                    end_time = time.time()

                    gathering_time = (end_time-start_time)

                    if regularize_gathering:
                        regularized_time = random.gauss(regular_iteration_time_mean, regular_iteration_time_std_dev)
                        if regularized_time > gathering_time:
                            time.sleep(regularized_time - gathering_time)
                            gathering_time = regularized_time

                    print( 'Gathering time: ', gathering_time )
                    if ipc:
                        today = date.today()
                        #filename = ticker + "_" + today.strftime("%B_%d_%Y") + "_" + ( "Day" if datetime.now().hour < 19 else "Evening" ) + market_data_file_extension
                        filename = ticker + "_" + today.strftime("%B_%d_%Y") + "_" + "Day" + market_data_file_extension
                        ipcMessageQueue.append(filename)

            else: # not mpc

                start_time = time.time()
                gather_data_iteration( ticker, data_path, market_data_file_extension, orderbook_depth, last_trades_lookback_period_in_minutes, last_trades_lookahead_period_in_minutes, False )
                end_time = time.time()
                gathering_time = (end_time-start_time)

                if regularize_gathering:
                    regularized_time = random.gauss(regular_iteration_time_mean, regular_iteration_time_std_dev)
                    if regularized_time > gathering_time:
                        time.sleep(regularized_time - gathering_time)
                        gathering_time = regularized_time

                print( 'Gathering time: ', gathering_time )
                if ipc:
                    today = date.today()
                    # filename = ticker + "_" + today.strftime("%B_%d_%Y") + "_" + ( "Day" if datetime.now().hour < 19 else "Evening" ) + market_data_file_extension
                    filename = ticker + "_" + today.strftime("%B_%d_%Y") + "_" + "Day" + market_data_file_extension
                    ipcMessageQueue.append(filename)
                

        queue.push(ticker)
        queue.flush()