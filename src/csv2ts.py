# -*- coding: utf-8 -*-
__author__ = "gmartin"

import argparse

# from scipy.linalg import lstsq

# np.random.seed(0)


"""
csv2ts - convert csv file to ts (time series format)
       - replace ',' with ':' as a designator indicating the end of a variate time series
         sequence.
         For rpcs modeling, there are 6 variates and 1 label.

python3 src/csv2ts.py
"""


def csv2ts(fn_in: str, num_vars: int) -> None:
    "Convert csv file to time series by replacing ',' to ':' for each variate time series"

    Lines = []
    f_in = open(fn_in, "r")
    Lines = f_in.readlines()

    fn_out = fn_in.replace("csv", "ts")
    f_out = open(fn_out, "w")

    for i, line in enumerate(Lines):
        # print(f" {i} {line.strip()}")

        comma_indices = [j for j, char in enumerate(line) if char == ","]
        n_commas = len(comma_indices)
        series_len = n_commas // num_vars

        # print(f"\nn_comas {n_commas}, series_len: {series_len})")
        # print(line)

        # replace every series_len comma with a 'colon' = :
        line_list = list(line)

        for j in range(num_vars):
            comma_idx = series_len - 1 + j * series_len
            line_idx = comma_indices[comma_idx]
            line_list[line_idx] = ":"

        line_colons = "".join(line_list)

        # print("':' added:")
        # print(line_colons)

        f_out.write(line_colons)

    f_in.close()
    f_out.close()


def _main(args):

    print("starting:")

    print(f"\nprocessing {args.train_path}...")
    csv2ts(fn_in=args.train_path, num_vars=args.num_variates)

    print(f"\nprocessing {args.valid_path}...")
    csv2ts(fn_in=args.valid_path, num_vars=args.num_variates)

    print(f"\nprocessing {args.test_path}...")
    csv2ts(fn_in=args.test_path, num_vars=args.num_variates)

    print("\ndone!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train_path",
        type=str,
        default="classification/rpcs_datasets/train_df_group_cluster_0_days.csv",
        help="path to train_df.csv",
    )
    parser.add_argument(
        "--valid_path",
        type=str,
        default="classification/rpcs_datasets/val_df_group_cluster_0_days.csv",
        help="path to valid_df.csv",
    )

    parser.add_argument(
        "--test_path",
        type=str,
        default="classification/rpcs_datasets/test_df_group_cluster_0_days.csv",
        help="path to test_df.csv",
    )

    parser.add_argument(
        "--num_variates", type=int, default=6, help="number of variates in time series."
    )

    parsed_flags, unparsed = parser.parse_known_args()

    # Call main
    _main(parsed_flags)
