# -*- coding: utf-8 -*-
__author__ = "gmartin"

import argparse
import os
import random
# np.random.seed(0)

"""
ts2ts_retrain - convert ts file to ts (time series format)
    - combine risk_on and risk_off time series retrain data (equal number of samples from each)
    - split dataset into 80 - 10 - 10 : train - valid - test

python3 src/ts2ts_retrain.py
"""

def get_sorted_ts_files(directory_path):
    """
    Returns a sorted list of .ts files in the given directory.

    Args:
        directory_path: The path to the directory.

    Returns:
        A list of .ts filenames, sorted alphabetically.
    """
    ts_files = [filename for filename in os.listdir(directory_path) if filename.endswith(".ts")]
    ts_files.sort()
    return ts_files

def split_list(data: list):
    """
    Splits a list into an 80 - 10 - 10 split
    """
    random.shuffle(data)
    n = len(data)
    
    split_80 = int(n * 0.8)
    split_10_1 = int(n * 0.1)

    list_80 = data[:split_80]
    list_10_1 = data[split_80:split_80 + split_10_1]
    list_10_2 = data[split_80 + split_10_1:]

    return list_80, list_10_1, list_10_2

def create_file(dir_path_out: str,
                fn_out: str,
                ts_off: list,
                ts_on: list,
                dir_path_off: str, 
                dir_path_on: str):
    """
    Create a time series file from a list of time series files.
    - copy the first file to the output, in it's entireity
    - for all other files:
        - open file file and read all the line
        - write all lines to the output file, except the first lines that starts with an '@'
    - alternate the read and write from the ts_off and ts_on list
    - upon completion, close the output file
    """

    header = '@problemName RPCS\n@timeStamps false\n@missing false\n@univariate false\n@dimensions 6\n@equallength false\n@classLabel true 0 1\n@data\n'
    
    # create the output file and make available for write:
    file_out_path = os.path.join(dir_path_out, fn_out)
    file_out = open(file_out_path, "w")

    file_out.write(header)

    # read a file from ts_off and ts_on lists and write to the file out
    for file_nm_off, file_nm_on in zip(ts_off, ts_on):
        file_off_pth = os.path.join(dir_path_off, file_nm_off)
        file_on_pth = os.path.join(dir_path_on, file_nm_on)

        n_rows_off, rows_off = process_file(file_off_pth)
        n_rows_on, rows_on = process_file(file_on_pth)
                
        for row_off in rows_off:
            # skip first 8 rows containing @:
            if '@' not in row_off:           
                file_out.write(row_off)

        for row_on in rows_on:
            # skip first 8 rows containing @:
            if '@' not in row_on:           
                file_out.write(row_on)

    file_out.close()
 

def process_file(file_path):
    """
    Opens a text file, counts the number of rows, and returns the rows

    Args:
        file_path (str): The path to the text file.

    Returns:
        tuple: A tuple containing the number of rows and the rows
               Returns (0, []) if the file is empty or an error occurs.
    """
    try:
        with open(file_path, 'r') as file:
            rows = file.readlines()
            num_rows = len(rows)
            return num_rows, rows
    except FileNotFoundError:
        print(f"Error: File not found at path: {file_path}")
        return 0, []
    except Exception as e:
         print(f"An error occurred: {e}")
         return 0, []

def ts2ts_retrain(dir_path_off: str,
                  dir_path_on: str,
                  dir_path_train: str,
                  dir_path_test: str,
                  dir_path_valid: str) -> None:
    '''
    - Get a list of files in risk_off dir
    - Get a list of files in risk_on  dir
    = Randomly select an equal number of files from risk_off that equals the number of samples in risk_on
    - Split the lists into 80 - 10 - 10
    - Create ts.TRAIN
    - Create ts.TEST
    - Create ts.VALID
    '''

    ts_files_off = get_sorted_ts_files(dir_path_off)
    ts_files_on = get_sorted_ts_files(dir_path_on)

    n_files_off = len(ts_files_off)
    n_files_on = len(ts_files_on)
    
    print(f'n_files_off: {n_files_off} n_files_on: {n_files_on}')

    # adjust number of risk off files to match number of risk on files
    if n_files_off > n_files_on:
        print('adjust n_files_off')
        ts_files_off = random.sample(ts_files_off, n_files_on)
        n_files_off = len(ts_files_off)

    print(f'n_files_off: {n_files_off} n_files_on: {n_files_on}\n')

    # distribute the n_files into train - test - valid: 80 - 10 - 10
    ts_off_trn, ts_off_valid, ts_off_tst = split_list(ts_files_off)
    ts_on_trn, ts_on_valid, ts_on_tst = split_list(ts_files_on)

    print(f'ts_off: {len(ts_off_trn)} {len(ts_off_valid)} {len(ts_off_tst)}')
    print(f'ts_on:  {len(ts_on_trn)} {len(ts_on_valid)} {len(ts_on_tst)}\n') 

    create_file(dir_path_train, 'RPCS_RETRAIN_TRAIN.ts', ts_off_trn, ts_on_trn, dir_path_off, dir_path_on)     
    create_file(dir_path_test, 'RPCS_RETRAIN_TEST.ts', ts_off_tst, ts_on_tst, dir_path_off, dir_path_on)     
    create_file(dir_path_valid, 'RPCS_RETRAIN_VALID.ts', ts_off_valid, ts_on_valid, dir_path_off, dir_path_on)
 
def _main(args):

    print("starting:")

    print(f"\nprocessing...")
    ts2ts_retrain(dir_path_off=args.risk_off_path,
                  dir_path_on=args.risk_on_path,
                  dir_path_train=args.train_out_path,
                  dir_path_test=args.test_out_path,
                  dir_path_valid=args.valid_out_path)

    print("\ndone!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--risk_off_path",
        type=str,
        default="DTS/Hawkeye_Flight/HFML/data/fpn_retrain_ts_data/risk_off",
        help="path to risk_off directory",
    )
    parser.add_argument(
        "--risk_on_path",
        type=str,
        default="DTS/Hawkeye_Flight/HFML/data/fpn_retrain_ts_data/risk_on",
        help="path to risk_on directory",
    )

    parser.add_argument(
        "--train_out_path",
        type=str,
        default="DTS/Hawkeye_Flight/HFML/data/fpn_retrain_ts_data/train",
        help="path to train output directory",
    )

    parser.add_argument(
        "--test_out_path",
        type=str,
        default="DTS/Hawkeye_Flight/HFML/data/fpn_retrain_ts_data/test",
        help="path to test output directory",
    )

    parser.add_argument(
        "--valid_out_path",
        type=str,
        default="DTS/Hawkeye_Flight/HFML/data/fpn_retrain_ts_data/valid",
        help="path to valid output directory",
    )

    parsed_flags, unparsed = parser.parse_known_args()

    # Call main
    _main(parsed_flags)
