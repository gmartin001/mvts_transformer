# -*- coding: utf-8 -*-
__author__ = "gmartin"

import argparse
import os
import random
# np.random.seed(0)

"""
ts2ts - convert ts file to ts (time series format)
       - 

python3 src/ts2ts.py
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

def process_file(file_path):
    """
    Opens a text file, counts the number of rows, and returns the last character of each row.

    Args:
        file_path (str): The path to the text file.

    Returns:
        tuple: A tuple containing the number of rows and a list of the last characters of each row.
               Returns (0, []) if the file is empty or an error occurs.
    """
    try:
        with open(file_path, 'r') as file:
            rows = file.readlines()
            num_rows = len(rows)
            last_characters = [row.rstrip()[-1] if row.strip() else '' for row in rows]
            return num_rows, last_characters
    except FileNotFoundError:
        print(f"Error: File not found at path: {file_path}")
        return 0, []
    except Exception as e:
         print(f"An error occurred: {e}")
         return 0, []

def count_string_occurrences(string_list, target_string):
    """
    Counts the number of times a target string appears in a list of strings.

    Args:
        string_list: A list of strings.
        target_string: The string to count occurrences of.

    Returns:
        The number of times the target string appears in the list.
    """
    count = 0
    for string in string_list:
        count += string.count(target_string)
    return count

def distribute_integers(N, frac1=0.8, frac2=0.1):
    """
    Distributes integers from 0 to N-1 into three sets with specified proportions.

    Args:
        N: The upper limit of the integer range (exclusive).

    Returns:
        A tuple containing three sets (lists): set1 (80%), set2 (10%), set3 (10%).
    """

    # Create a list of integers from 0 to N-1
    numbers = list(range(N))

    # Shuffle the numbers randomly
    random.shuffle(numbers)

    # Calculate the sizes of the sets
    set1_size = int(frac1 * N)
    set2_size = int(frac2 * N)
    set3_size = N - set1_size - set2_size

    # Create the sets
    set1 = numbers[:set1_size]
    set2 = numbers[set1_size:set1_size + set2_size]
    set3 = numbers[set1_size + set2_size:]

    return sorted(set1), sorted(set2), sorted(set3)

def verify_rows(file_path):
    # verify rows:
    with open(file_path, 'r') as file:
        rows = file.readlines()
        num_rows = len(rows)
        print(f'\nfile_path: {file_path}')
        print(f'n_rows: {num_rows}')


def ts2ts(dir_path: str, dir_path_out) -> None:
    '''
    Read time series formattd data from the 63 buno_xx.ts text file.
    Each row is properly formatted times series data sequence record (sample).
    Read the label and categorize as eiither "risk on" or "risk off'
    Create a list of all the "risk on" and "risk off" samples.
    Randomly split all the data into a 80-10-10 split of train-valid-test
    Copy all the records for train to a train file (include "risk on" and "risk off")
    Copy all the records for valid to a valid file (include "risk on" and "risk off")
    Copy all the records for test  to a test  file (include "risk on" and "risk off")
    Write the required header info to the train, valid and test dataset files.
    '''

    ts_files = get_sorted_ts_files(dir_path)

    n_files = len(ts_files)
    print(f'n_files: {n_files}')

    count0 = 0
    count1 = 0
    count = 0

    for ts_file in ts_files:
        # print(ts_file)
        fp = os.path.join(dir_path, ts_file )
        n_rows, labels = process_file(fp)
        n_zero = count_string_occurrences(labels, '0')
        n_one = count_string_occurrences(labels, '1')
        print(f'file: {ts_file} rows: {n_rows} n_0: {n_zero}, n_1: {n_one} labels: {labels}')
        count0 += n_zero
        count1 += n_one
        count += n_rows
    print(f'\ntotal: {count} 1: {count1} 0: {count0}')

    train0, valid0, test0 = distribute_integers(count0)

    print(f'\ncount0: {count0} n_train0: {len(train0)} n_valid0: {len(valid0)} n_test0: {len(test0)}')
    print(f'\ntrain0: {train0}')
    print(f'\nvalid0: {valid0}')
    print(f'\ntest0: {test0}')

    train1, valid1, test1 = distribute_integers(count1)

    print(f'\ncount1: {count1} n_train0: {len(train1)} n_valid1: {len(valid1)} n_test1: {len(test1)}')
    print(f'\ntrain1: {train1}')
    print(f'\nvalid1: {valid1}')
    print(f'\ntest1: {test1}')

    # open train, valid and test files for writing:
    train_out_pn = os.path.join(dir_path_out, 'train_' + dir_path.split('/')[-1] + '.ts')
    valid_out_pn = os.path.join(dir_path_out, 'valid_' + dir_path.split('/')[-1] + '.ts')
    test_out_pn = os.path.join(dir_path_out, 'test_' + dir_path.split('/')[-1] + '.ts')

    print('')
    print(f'train_out_pn: {train_out_pn}')
    print(f'valid_out_pn: {valid_out_pn}')
    print(f'test_out_pn: {test_out_pn}')

    train_out = open(train_out_pn, "w")
    valid_out = open(valid_out_pn, "w")
    test_out = open(test_out_pn, "w")

    # open each file and copy each time series string to the appropriate output file:
    cnt0 = 0
    cnt1 = 0
    for ts_file in ts_files:
        print(f'\n{ts_file}')
        fp = os.path.join(dir_path, ts_file )
        with open(fp, 'r') as file:
            rows = file.readlines()
            num_rows = len(rows)
            for row in rows:
                label = row.rstrip()[-1]
                print(f'label: {label}')
                if label == '1':
                    if cnt1 in train1:
                        train_out.write(row)
                        train1.remove(cnt1)
                        cnt1 += 1
                    elif cnt1 in valid1:
                        valid_out.write(row)
                        valid1.remove(cnt1)
                        cnt1 += 1
                    elif cnt1 in test1:
                        test_out.write(row)
                        test1.remove(cnt1)
                        cnt1 += 1
                    else:
                        print('label 1 error')
                        exit()
                elif label == '0':
                    if cnt0 in train0:
                        train_out.write(row)
                        train0.remove(cnt0)
                        cnt0 += 1
                    elif cnt0 in valid0:
                        valid_out.write(row)
                        valid0.remove(cnt0)
                        cnt0 += 1
                    elif cnt0 in test0:
                        test_out.write(row)
                        test0.remove(cnt0)
                        cnt0 += 1
                    else:
                        print('label 0 error')
                        exit()

    train_out.close()
    valid_out.close()
    test_out.close()

    verify_rows(train_out_pn)
    verify_rows(valid_out_pn)
    verify_rows(test_out_pn)

    print(f'\ntrain0: {len(train0)} n_valid0: {len(valid0)} n_test0: {len(test0)}')
    print(f'train0: {train0}')
    print(f'valid0: {valid0}')
    print(f'test0: {test0}')

    print(f'\nn_train1: {len(train1)} n_valid1: {len(valid1)} n_test1: {len(test1)}')
    print(f'train1: {train1}')
    print(f'valid1: {valid1}')
    print(f'test1: {test1}')


def _main(args):

    print("starting:")

    print(f"\nprocessing {args.cluster_0_dir_path}...")
    ts2ts(dir_path=args.cluster_0_dir_path, dir_path_out=args.cluster_out_dir)

    print(f"\nprocessing {args.cluster_30_dir_path}...")
    ts2ts(dir_path=args.cluster_30_dir_path, dir_path_out=args.cluster_out_dir)

    print(f"\nprocessing {args.group_cluster_0_dir_path}...")
    ts2ts(dir_path=args.group_cluster_0_dir_path, dir_path_out=args.cluster_out_dir)

    print(f"\nprocessing {args.group_cluster_30_dir_path}...")
    ts2ts(dir_path=args.group_cluster_30_dir_path, dir_path_out=args.cluster_out_dir)
    print("\ndone!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cluster_0_dir_path",
        type=str,
        default="DTS/Hawkeye_Flight/HFML/data/bit_code_clustering/cluster_0_days",
        help="path to cluster_0_days directory",
    )
    parser.add_argument(
        "--cluster_30_dir_path",
        type=str,
        default="DTS/Hawkeye_Flight/HFML/data/bit_code_clustering/cluster_30_days",
        help="path to cluster_30_days directory",
    )

    parser.add_argument(
        "--group_cluster_0_dir_path",
        type=str,
        default="DTS/Hawkeye_Flight/HFML/data/bit_code_clustering/group_cluster_0_days",
        help="path to group_cluster_0_days directory",
    )

    parser.add_argument(
        "--group_cluster_30_dir_path",
        type=str,
        default="DTS/Hawkeye_Flight/HFML/data/bit_code_clustering/group_cluster_30_days",
        help="path to group_cluster_30_days directory",
    )

    parser.add_argument(
        "--cluster_out_dir",
        type=str,
        default="DTS/Hawkeye_Flight/HFML/data/bit_code_clustering/cluster_out",
        help="path to output directory",
    )

    parsed_flags, unparsed = parser.parse_known_args()

    # Call main
    _main(parsed_flags)
