#!/usr/bin/env python
# coding: utf-8

# In[2]:

'''
Evaluate new datasets for PdM evaluation:
  mission_systems_2024-03-24_1y.parquet
  rpcs_signals_2024-03-24_1y.parquet
conda activate mvtst
python3 scripts/RPCS_torch_train_pq_pdm.py
'''

import csv
import datetime
import json
import math
import os
import random
import re
import shutil
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

warnings.simplefilter("ignore")

checkpointfile = "./checkpoint.json"

# os.system("ldconfig")

from torch.multiprocessing import set_start_method

try:
    set_start_method("spawn")
except RuntimeError:
    pass

import torch
import torch.nn as nn
import torch.random
from torch.distributions import Normal

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)

_flight_package_name_re = re.compile("(\d{6})_(\d{8})_(\d{6})_(\d{3})")


def normalize_flight_package_name(name):
    match = _flight_package_name_re.search(name)
    if match:
        return match.group(0)
    return name


def parse_flight_package_name(name):
    match = _flight_package_name_re.search(name)
    if match:
        buno = match.group(1)
        date = match.group(2)
        time = match.group(3)
        ms = match.group(4)
        timestamp = datetime.datetime(
            year=int(date[:4]),
            month=int(date[4:6]),
            day=int(date[6:8]),
            hour=int(time[:2]),
            minute=int(time[2:4]),
            second=int(time[4:6]),
            microsecond=int(ms) * 1000,
        )
        return (buno, timestamp)
    else:
        return None


q = """Select flight_package_name,
date_and_time,
segment_number,
ifpm_version,
((cast(conv(substr(hum_b, 7,20), 2, 10) as double) * 1.26) - 175) AS hum_b,
((cast(conv(substr(sec_hi_pre, 7,20), 2, 10) as double) * 0.51) - 12.5) AS sec_hi_pre,
((cast(conv(substr(h_temp, 7,20), 2, 10) as double) * 0.67) + 38) AS h_temp,
((cast(conv(substr(d_pres, 7,20), 2, 10) as double) * 0.05) - 2.5) AS d_pres, 
((cast(conv(substr(hum_a, 7,20), 2, 10) as double) * 1.26) - 175) AS hum_a,
((cast(conv(substr(man_pre, 7,20), 2, 10) as double) * 0.51) - 12.5) AS man_pre,
((cast(conv(substr(pri_hi_pre, 7,20), 2, 10) as double) * 0.51) - 12.5) AS pri_hi_pre
from e2flt.mission_systems_rpcs"""


def collect_dataset(df, fn_csv):
    dataset_list = []
    count = 0
    count0 = 0
    count1 = 0
    print("colleting data...")
    for name, gdata in df.groupby("flight_package_name"):
        gdata.sort_values("date_and_time", inplace=True)
        data, target = splitxy(gdata)
        # print(f"i: {count} data: {data.values} target: {target.values}")
        data_arr = np.array(data.values)
        data_arr = np.around(data_arr, decimals=6)
        label = target.values[0]
        if label == 0:
            label = 1
            count1 += 1
        else:
            label = 0
            count0 += 1
        # print(f"data_arr.shape: {data_arr.shape} label: {label}")
        data_list = data_arr.T.flatten().tolist()
        data_list.append(label)
        # print(f"len(data_list): {len(data_list)} data_list: {data_list}")
        dataset_list.append(data_list)
        count += 1
        # if count > 100:
        #     with open(fn_csv, "w", newline="\n") as file:
        #         writer = csv.writer(file)
        #         # Write the data to the CSV file
        #         writer.writerows(dataset_list)
        #     break
    # exit()
    print(
        f"writing to: {fn_csv} rows: {len(dataset_list)} count: {count} count0: {count0} count1: {count1}"
    )
    with open(fn_csv, "w", newline="\n") as file:
        writer = csv.writer(file)
        # Write the data to the CSV file
        writer.writerows(dataset_list)


# with phk.new_hive_session() as s:
#     df = s.query(q).data_frame()

file_rpcs_sig_pq = "data/rpcs_signals_2024-03-24_1y.parquet"
file_mission_sys_pq = "data/mission_systems_2024-03-24_1y.parquet"

df_sig_tst = pd.read_parquet(file_rpcs_sig_pq)
df_msn_tst = pd.read_parquet(file_mission_sys_pq)

print("")
print("df_sig_tst.info()")
print(df_sig_tst.info())

'''
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 537847 entries, 0 to 537846
Data columns (total 11 columns):
 #   Column               Non-Null Count   Dtype         
---  ------               --------------   -----         
 0   flight_package_name  537847 non-null  object        
 1   date_and_time        537847 non-null  datetime64[us]
 2   segment_number       537847 non-null  object        
 3   ifpm_version         537847 non-null  object        
 4   hum_b                537847 non-null  float64       
 5   sec_hi_pre           537847 non-null  float64       
 6   h_temp               537847 non-null  float64       
 7   d_pres               537847 non-null  float64       
 8   hum_a                537847 non-null  float64       
 9   man_pre              537847 non-null  float64       
 10  pri_hi_pre           537847 non-null  float64       
dtypes: datetime64[us](1), float64(7), object(3)
memory usage: 45.1+ MB
None
'''

print("")
print("df_sig_tst.columns:")
print(df_sig_tst.columns)

'''
Index(['flight_package_name', 'date_and_time', 'segment_number',
       'ifpm_version', 'hum_b', 'sec_hi_pre', 'h_temp', 'd_pres', 'hum_a',
       'man_pre', 'pri_hi_pre'],
      dtype='object')
'''

print("")
print("df_sig_tst.head(2)")
print(df_sig_tst.head(2))

'''
          flight_package_name       date_and_time segment_number ifpm_version   hum_b  sec_hi_pre  h_temp  d_pres  hum_a  man_pre  pri_hi_pre  
0  168992_20240718_163030_450 2024-07-18 17:16:15              1         v127  -175.0       -12.5    38.0    -2.5 -175.0    -12.5       -12.5
1  168992_20240718_163030_450 2024-07-18 17:17:15              1         v127  -175.0       -12.5    38.0    -2.5 -175.0    -12.5       -12.5    
'''

print("")
print("len(df_sig_tst)")
print(len(df_sig_tst))  # 537,847

df_sig_tst = df_sig_tst.drop_duplicates()

print("")
print("len(df_sig_tst)")
print(len(df_sig_tst))  # 537,847


print("")
print("df_msn_tst.info()")
print(df_msn_tst.info())

'''
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 4575863 entries, 0 to 4575862
Data columns (total 36 columns):
 #   Column                Dtype         
---  ------                -----         
 0   flight_package_name   object        
 1   date_and_time         datetime64[us]
 2   buno                  object        
 3   segment_number        int32         
 4   ifpm_version          object        
 5   index                 int32         
 6   intermittent_display  object        
 7   intermittent_count    float64       
 8   is_intermittent       bool          
 9   bit_code              int32         
 10  description           object        
 11  subsystem             object        
 12  critical              object        
 13  ietm                  object        
 14  condition_set_reset   object        
 15  bit                   object        
 16  evaluation_result     object        
 17  is_ground_mode        bool          
 18  is_no_show            bool          
 19  is_limited            bool          
 20  is_ghost_list         bool          
 21  is_false_alarm        bool          
 22  is_show_condition     bool          
 23  is_maintenance        bool          
 24  wuc                   object        
 25  jcn                   object        
 26  wuc_position          object        
 27  primary_ref_des       object        
 28  secondary_ref_des     object        
 29  tertiary_ref_des      object        
 30  elevate               object        
 31  fault_status          object        
 32  fault_type            object        
 33  group_member          object        
 34  sdr_loaded_ts         datetime64[us]
 35  flight_year_month     object        
dtypes: bool(8), datetime64[us](2), float64(1), int32(3), object(22)
memory usage: 960.1+ MB
None
'''

print("")
print("df_msn_tst.columns:")
print(df_msn_tst.columns)

'''
Index(['flight_package_name', 'date_and_time', 'buno', 'segment_number',
       'ifpm_version', 'index', 'intermittent_display', 'intermittent_count',
       'is_intermittent', 'bit_code', 'description', 'subsystem', 'critical',
       'ietm', 'condition_set_reset', 'bit', 'evaluation_result',
       'is_ground_mode', 'is_no_show', 'is_limited', 'is_ghost_list',
       'is_false_alarm', 'is_show_condition', 'is_maintenance', 'wuc', 'jcn',
       'wuc_position', 'primary_ref_des', 'secondary_ref_des',
       'tertiary_ref_des', 'elevate', 'fault_status', 'fault_type',
       'group_member', 'sdr_loaded_ts', 'flight_year_month'],
      dtype='object')
'''

print("")
print("df_msn_tst.head(2)")
print(df_msn_tst.head(2))

'''
          flight_package_name       date_and_time    buno  segment_number ifpm_version  index intermittent_display  intermittent_count is_intermittent  bit_code     description subsystem critical                                               ietm condition_set_reset  bit  evaluation_result is_ground_mode  is_no_show  is_limited is_ghost_list  is_false_alarm  is_show_condition  is_maintenance   wuc  jcn wuc_position primary_ref_des secondary_ref_des tertiary_ref_des elevate fault_status fault_type group_member       sdr_loaded_ts flight_year_month 
0  169078_20240817_161033_138 2024-08-17 16:44:00  169078              14         v123      1                 None                 NaN           False    992052     MC Power On       ALL     INFO                                               None      CONFIRMED_TRUE None              None           False       False       False         False           False               True           False  None None         None            None              None             None    None         None       None         None 2024-10-01 16:08:36            202408
1  169078_20240817_161033_138 2024-08-17 16:45:09  169078              14         v123      2                 None                 0.0           False     11511  NFS1 LINK TEST       MCD     NCUI  E2HAWKEYEE2D-30003-00001-42&DMC-E2HAWKEYEE2D-A...      CONFIRMED_TRUE None              IFPM            True       False       False         False           False               True           False  None None         None            None              None             None    None         None       None       NO_GRP 2024-10-01 16:08:36            202408
'''

print("")
print("len(df_msn_tst)")
print(len(df_msn_tst))  # 4.575.863

df_msn_tst = df_msn_tst.drop_duplicates()

print("")
print("len(df_msn_tst)")
print(len(df_msn_tst))  # 4.575.863


file_df = "data/rpcs_train_data/e2d_rpcs_signals.parquet"
df = pd.read_parquet(file_df)

print("")
print("df.info()")
print(df.info())  # 4,047,600, 4,055,859

'''
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 4055859 entries, 0 to 4055858
Data columns (total 11 columns):
 #   Column               Dtype         
---  ------               -----         
 0   flight_package_name  object        
 1   date_and_time        datetime64[ns]
 2   segment_number       object        
 3   ifpm_version         object        
 4   hum_b                float64       
 5   sec_hi_pre           float64       
 6   h_temp               float64       
 7   d_pres               float64       
 8   hum_a                float64       
 9   man_pre              float64       
 10  pri_hi_pre           float64       
dtypes: datetime64[ns](1), float64(7), object(3)
memory usage: 340.4+ MB
None
'''

print("")
print("df.columns:")
print(df.columns)

'''
Index(['flight_package_name', 'date_and_time', 'segment_number',
       'ifpm_version', 'hum_b', 'sec_hi_pre', 'h_temp', 'd_pres', 'hum_a',
       'man_pre', 'pri_hi_pre'],
      dtype='object')
'''

print("")
print("df.head(2)")
print(df.head(2))

'''
          flight_package_name       date_and_time segment_number ifpm_version hum_b  sec_hi_pre  h_temp  d_pres  hum_a  man_pre  pri_hi_pre 
0  166502_20010101_120105_175 2010-12-16 16:10:08              1          N/A 10.22        1.78   62.79   -0.75 -79.24    17.08        1.78  
1  166502_20010101_120105_175 2010-12-16 16:11:08              1          N/A 10.22        1.78   62.79   -0.75 -79.24    17.08        1.78   
'''

print("")
print("len(df)")
print(len(df))  # 4,055,859

# exit()

df = df.drop_duplicates()

print("")
print("len(df)")
print(len(df))  # 4,055,664

print("")
print("df['pri_hi_pre'].max()")
print(df["pri_hi_pre"].max())
# -12.5000000000000000 - prev
# 117.55000000000001

print("")
print("df['pri_hi_pre'].min()")
print(df["pri_hi_pre"].min())
# -12.5000000000000000

# exit()


# with phk.new_impala_session() as s:
#     bit_df = s.query(
#         "select * from e2flt.mission_systems where bit_code in (26320,26321)"
#     ).data_frame()

file_bit_df = "data/rpcs_train_data/e2d_rpcs_hh_bit.parquet"
bit_df = pd.read_parquet(file_bit_df)

print("")
print("bit_df.info()")
print(bit_df.info())  # 49,774

'''
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 49774 entries, 0 to 49773
Data columns (total 36 columns):
 #   Column                Non-Null Count  Dtype         
---  ------                --------------  -----         
 0   flight_package_name   49774 non-null  object        
 1   date_and_time         49774 non-null  datetime64[ns]
 2   buno                  49774 non-null  object        
 3   segment_number        49774 non-null  int64         
 4   ifpm_version          49774 non-null  object        
 5   index                 49774 non-null  int64         
 6   intermittent_display  216 non-null    object        
 7   intermittent_count    49774 non-null  int64         
 8   is_intermittent       49774 non-null  bool          
 9   bit_code              49774 non-null  int64         
 10  description           49774 non-null  object        
 11  subsystem             49774 non-null  object        
 12  critical              49774 non-null  object        
 13  ietm                  31355 non-null  object        
 14  condition_set_reset   49774 non-null  object        
 15  bit                   0 non-null      float64       
 16  evaluation_result     23181 non-null  object        
 17  is_ground_mode        49774 non-null  bool          
 18  is_no_show            49774 non-null  bool          
 19  is_limited            49774 non-null  bool          
 20  is_ghost_list         49774 non-null  bool          
 21  is_false_alarm        49774 non-null  bool          
 22  is_show_condition     49774 non-null  bool          
 23  is_maintenance        49774 non-null  bool          
 24  wuc                   3818 non-null   object        
 25  jcn                   0 non-null      float64       
 26  wuc_position          3818 non-null   object        
 27  primary_ref_des       3255 non-null   object        
 28  secondary_ref_des     3255 non-null   object        
 29  tertiary_ref_des      3255 non-null   object        
 30  elevate               22700 non-null  object        
 31  fault_status          0 non-null      float64       
 32  fault_type            26638 non-null  object        
 33  group_member          49719 non-null  object        
 34  sdr_loaded_ts         49774 non-null  datetime64[ns]
 35  flight_year_month     49774 non-null  object        
dtypes: bool(8), datetime64[ns](2), float64(3), int64(4), object(19)
memory usage: 11.0+ MB
None
'''

print("")
print("bit_df.columns:")
print(bit_df.columns)

'''
Index(['flight_package_name', 'date_and_time', 'buno', 'segment_number',
       'ifpm_version', 'index', 'intermittent_display', 'intermittent_count',
       'is_intermittent', 'bit_code', 'description', 'subsystem', 'critical',
       'ietm', 'condition_set_reset', 'bit', 'evaluation_result',
       'is_ground_mode', 'is_no_show', 'is_limited', 'is_ghost_list',
       'is_false_alarm', 'is_show_condition', 'is_maintenance', 'wuc', 'jcn',
       'wuc_position', 'primary_ref_des', 'secondary_ref_des',
       'tertiary_ref_des', 'elevate', 'fault_status', 'fault_type',
       'group_member', 'sdr_loaded_ts', 'flight_year_month'],
      dtype='object')
'''

print("")
print("bit_df.head(2)")
print(bit_df.head(2))

'''
          flight_package_name       date_and_time    buno  segment_number ifpm_version  index intermittent_display  intermittent_count is_intermittent  bit_code                             description subsystem critical                                               ietm condition_set_reset  bit evaluation_result  is_ground_mode  is_no_show is_limited  is_ghost_list  is_false_alarm  is_show_condition is_maintenance    wuc  jcn wuc_position primary_ref_des secondary_ref_des tertiary_ref_des elevate  fault_status fault_type group_member       sdr_loaded_ts flight_year_month
0  169078_20240817_161033_138 2024-08-17 16:45:12  169078              14         v123      3                 None                   0           False     26320  RPCS ADVISE: PRODUCT AIR HUMIDITY HIGH     RADAR       CI  E2HAWKEYEE2D-30003-00001-21&DMC-E2HAWKEYEE2D-A...      CONFIRMED_TRUE  NaN              IFPM            True       False      False          False           False              False          False  41600  NaN        41600            None              None             None    CAUT           NaN        EXC       NO_GRP 2024-10-01 16:08:36            202408
1  169078_20240817_161033_138 2024-08-17 17:36:32  169078              14         v123    655                 None                   1           False     26320  RPCS ADVISE: PRODUCT AIR HUMIDITY HIGH     RADAR       CI  E2HAWKEYEE2D-30003-00001-21&DMC-E2HAWKEYEE2D-A...     CONFIRMED_FALSE  NaN              IFPM            True       False      False          False           False              False          False  41600  NaN        41600            None              None             None    CAUT           NaN        EXC       NO_GRP 2024-10-01 16:08:36            202408 
'''

# exit()

fp_list = sorted(bit_df.flight_package_name.unique())

print("")
print("len(fp_list)")
print(len(fp_list))  # 7,144

# exit()

# with phk.new_impala_session() as s:
#     rcdf = s.query(
#         "select buno,flight_package_name,count(*) as rowcount from e2flt.mission_systems_rpcs group by buno, flight_package_name"
#     ).data_frame()

file_rc_df = "data/rpcs_train_data/e2d_mission_systems_rpcs_rowcount.parquet"
rcdf = pd.read_parquet(file_rc_df)

print("")
print("rcdf.info()")
print(rcdf.info())  # 22,705

'''
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 22705 entries, 0 to 22704
Data columns (total 3 columns):
 #   Column               Non-Null Count  Dtype 
---  ------               --------------  ----- 
 0   buno                 22705 non-null  object
 1   flight_package_name  22705 non-null  object
 2   rowcount             22705 non-null  int64 
dtypes: int64(1), object(2)
memory usage: 532.3+ KB
None
'''

print("")
print("rcdf.columns:")
print(rcdf.columns)

'''
Index(['buno', 'flight_package_name', 'rowcount'], dtype='object')
'''

print("")
print("rcdf.head(2)")
print(rcdf.head(2))

'''
     buno         flight_package_name  rowcount
0  169867  169867_20240314_173637_450        80
1  168594  168594_20240902_170907_025       206
'''

exit()

rcdfi = rcdf.set_index(["buno", "flight_package_name"])

print('rcdfi.info()')
print(rcdfi.info())


crc = rcdfi["rowcount"].sort_index().groupby("buno").expanding().sum()

# print('\ncrc.info()')
# print(crc.info())

crc = crc.droplevel(0)
crc.name = "crc"

print('\ncrc.info()')
print(crc.info())


rcdfi["crc"] = crc

print("")
print("rcdfi.info()")
print(rcdfi.info())  # xx,xx


print("")
bit_df["buno"] = bit_df["flight_package_name"].apply(lambda x: x[:6])

fbit_df = bit_df  # [bit_df.is_ground_mode==False]

mdf = pd.merge(rcdfi, fbit_df, on=["buno", "flight_package_name"], how="left")

print("")
print("mdf.columns")df_msn_tst
print(mdf.columns)

print('')
print('mdf.info()')
print(mdf.info())

lbitc = mdf[mdf.bit_code == 26320.0].copy()
lbitc["bit_crc"] = lbitc.crc

# print("")
# print("lbitc.head(10) 1")
# print(lbitc.head(10))

print('')
print('lbitc.info()')
print(lbitc.info())

mlbitc = pd.merge_asof(
    lbitc.sort_values("date_and_time"),
    df[["date_and_time", "flight_package_name", "pri_hi_pre"]].sort_values(
        "date_and_time"
    ),
    on="date_and_time",
    by="flight_package_name",
)

print("")
print("mlbitc.info()")
print(mlbitc.info())


lbitc = mlbitc[mlbitc["pri_hi_pre"] > 10].copy()  # if true, then operational

# print("")
# print("mlbitc['pri_hi_pre'].max()")
# print(mlbitc["pri_hi_pre"].max())
# -12.5000000000000000

# print("")
# print("mlbitc['pri_hi_pre'].min()")
# print(mlbitc["pri_hi_pre"].min())
# -12.5000000000000000

# exit()

# print("")
# print("lbitc.head(10) 2")
# print(lbitc.head(10))


# merge rows with ppf back in by buno on nearset seh crc: cumulative rocw count: cumulative operational time
ttf_df = pd.merge_asof(
    mdf.sort_values(["crc"]),
    lbitc[["buno", "crc", "bit_crc"]].sort_values("crc"),  # next most recent failure
    on=["crc"],
    by=["buno"],
    direction="forward",
    suffixes=("", "_bit"),
)

print('ttf_df.info():')
print(ttf_df.info())
# print(ttf_df.head())

# time to ppf prop pitch failure:  ttf: 'time to failure': find next failure
ttf_df["ttf"] = ttf_df.bit_crc - ttf_df.crc  # count down timer
ttf_df["flight_year_month"] = ttf_df.flight_package_name.apply(lambda x: x[7:13])

# print("")
# print("ttf_df.head(10)")
# print(ttf_df.head(10))

# print("")
# print("ttf_df][crc, bit_crc]].head(10)")
# print(ttf_df[["crc", "bit_crc"]].head(10))

# exit()

remove_bunos = ("166502", "166501", "002044", "169991", "123456")

ttf_df = ttf_df[~ttf_df.buno.isin(remove_bunos)]

df["buno"] = df["flight_package_name"].apply(lambda x: x[:6])
df = df[
    (~df.buno.isin(remove_bunos))
    & (df.date_and_time > datetime.datetime(year=2002, day=1, month=1))
]
df = df.drop_duplicates(subset=["buno", "date_and_time"])

mdf = pd.merge(
    df, ttf_df[["flight_package_name", "ttf"]], on="flight_package_name", how="left"
).drop_duplicates()

mdf["flight_date"] = mdf.flight_package_name.apply(
    lambda x: parse_flight_package_name(x)[1]
)

min_data_rows = 32

fp_len = mdf.groupby("flight_package_name").size()
too_short_fps = fp_len[fp_len < min_data_rows].index

fmdf = mdf[~mdf["flight_package_name"].isin(too_short_fps)]

maxdate = fmdf[fmdf.flight_date < datetime.datetime.now()].flight_date.max()

cutdate = maxdate - datetime.timedelta(days=730)  # 2 years of days
valcutdate = maxdate - datetime.timedelta(days=365)  # 1 year of days

train_flag = fmdf.flight_date < cutdate
val_flag = fmdf.flight_date < valcutdate

# print("")
# print(f"len(train_flag): {len(train_flag)}")  # 3,642,097

# print("")
# print(f"len(val_flag): {len(val_flag)}")  # 3,652,097

_boundaries = np.asarray([10]) * 60  # [600]

print("")
print("_boundaries:")
print(_boundaries)  # [600]

print("")
print("_boundaries.shape:")
print(_boundaries.shape)  # (1,)


n_classes = len(_boundaries) + 1  # 1 + 1 = 2

print("")
print(f"n_classes: {n_classes}")  # 2

# exit()


#  TARGET = 0 CLASS!!! NOT 1!!!
def bandify(x):
    if x is None:
        return n_classes - 1
    if x >= 0:
        return min(n_classes - 1, np.sum(x > _boundaries))
    else:
        return n_classes - 1
    # return pl.select(c = pl.when(x>0).then(pl.min_horizontal(pl.lit(5),x//50)).otherwise(5))


def ohe(x, mx):
    """
    OHE: One Hot Encoder
    """
    out = [0.0] * mx
    out[int(x)] = 1.0
    return out


dropcols = ["segment_number", "ifpm_version"]

fmdf["label"] = fmdf["ttf"].apply(bandify)

train_df = fmdf[train_flag].drop(dropcols, axis=1).dropna().copy()
val_df = fmdf[(~train_flag) & val_flag].drop(dropcols, axis=1).dropna().copy()
test_df = fmdf[(~train_flag) & (~val_flag)].drop(dropcols, axis=1).dropna().copy()

print("")
#                  (3,642,097, 15)             (0, 13)                        (0, 13)                       (0, 13)
#                  (3,642,097, 15)             (2,536,929, 13)                (606,181, 13)                 (446,821, 13)
#                  (3,650,046, 15)             (2,548,824, 13)                (565,594, 13)                 (335,522, 13)
print(
    f"fmdf.shape: {fmdf.shape} train_df.shape: {train_df.shape} val_df.shape: {val_df.shape} test_df.shape: {test_df.shape}"
)

train_df.to_parquet("train_df.pq")
val_df.to_parquet("val_df.pq")
test_df.to_parquet("test_df.pq")

# exit()

# if not os.path.exists("../../rpcs_inference"):

#     # if the rpcs_inference directory is not present
#     # then create it.

#     print(" \n created directory: ../rpcs_inference")
#     os.makedirs("../../rpcs_inference")

# exit()

# device = torch.device("cuda")
# device = torch.device("cpu")

device_data_type = torch.float64
# device_data_type = torch.float32

# device_str = "MPS"
# device_str = 'GPU'
device_str = "CPU"
gpu_num = 0

# Get device.
if device_str == "MPS":
    # MacOS M1 MPS: Metal Performance Shaders
    device_name = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_name)
    device_data_type = torch.float32
    print("\nMPS available:", torch.backends.mps.is_available(), "using:", device_name)
elif device_str == "GPU":
    device_name = f"cuda:{gpu_num}" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    print("\nGPU available:", torch.cuda.is_available(), "using:", device_name)
else:
    device_name = "cpu"
    device = torch.device(device_name)
    print("\nusing CPU")

# exit()


class SignalClassifier(nn.Module):
    def __init__(self, n_inputs, n_outputs, n_hidden=64, filterlen=32):
        super().__init__()

        self.conv1d = nn.Conv1d(n_inputs, n_hidden, filterlen, bias=True)

        self.win_1 = torch.signal.windows.gaussian(
            self.conv1d.weight[:, 0, :].shape[0], std=2
        )

        self.dropout = nn.Dropout(p=0.25)

        self.conv1d_2 = nn.Conv1d(n_hidden, n_hidden, filterlen, bias=True)

        self.hidact = nn.GELU()

        self.mlp = nn.ModuleList()

        n_mlp = n_hidden
        mlp_factor = 2
        while n_mlp // mlp_factor > n_outputs:
            self.mlp.append(nn.Linear(n_mlp, n_mlp // mlp_factor))
            n_mlp = n_mlp // mlp_factor
        self.mlp.append(nn.Linear(n_mlp, n_outputs))

        self.outpool = nn.AdaptiveMaxPool1d(1)

    def forward(self, x):
        x = torch.permute(x, [0, 2, 1])
        x = self.conv1d(x)
        x = self.hidact(x)
        x = self.dropout(x)
        x = torch.permute(x, [0, 2, 1])
        for l in self.mlp:
            x = l(x)
            x = self.hidact(x)
        x = torch.permute(x, [0, 2, 1])
        x = self.outpool(x)[:, :, 0]
        return x


def build_model(n_inputs, n_outputs):
    r = SignalClassifier(n_inputs, n_outputs)
    return r


bvc = val_df["label"].value_counts()
val_df["label_weight"] = val_df["label"].apply(lambda x: 10000 / bvc[x])

bvc = train_df["label"].value_counts()
train_df["label_weight"] = train_df["label"].apply(lambda x: 10000 / bvc[x])

# DROP hum_b!!
# cols = ["hum_b", "sec_hi_pre", "h_temp", "d_pres", "hum_a", "man_pre", "pri_hi_pre"]
cols = ["sec_hi_pre", "h_temp", "d_pres", "hum_a", "man_pre", "pri_hi_pre"]


def splitxy(df):
    return df[cols], df["label"]


group_labels = [
    (name, data["label"].iloc[0])
    for name, data in train_df.groupby("flight_package_name")
]

# for i, group_label in enumerate(group_labels):
#     print(f" i: {i} name: {group_label[0]}, label: {group_label[1]} ")
#     if i > 100:
#         break
# exit()

train_label_counts = Counter([x[1] for x in group_labels])
train_label_weights = {k: 10000 / v for k, v in train_label_counts.items()}

group_weights = [train_label_weights[x[1]] for x in group_labels]

groupdata = {
    name: data.sort_values("date_and_time")
    for name, data in train_df.groupby("flight_package_name")
}

# print("")
# print("groupdate:")
# print(groupdata)

import torch.nn.functional as F


# PyTorch
class DiceLoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(DiceLoss, self).__init__()

    def forward(self, inputs, targets, smooth=1):

        # comment out if your model contains a sigmoid or equivalent activation layer
        inputs = F.sigmoid(inputs)

        # flatten label and prediction tensors
        inputs = inputs.view(-1)
        targets = targets.view(-1)

        intersection = (inputs * targets).sum()
        dice = (2.0 * intersection + smooth) / (inputs.sum() + targets.sum() + smooth)

        return 1 - dice


# PyTorch
class DiceBCELoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(DiceBCELoss, self).__init__()

    def forward(self, inputs, targets, smooth=1):

        # comment out if your model contains a sigmoid or equivalent activation layer
        inputs = F.sigmoid(inputs)

        # flatten label and prediction tensors
        inputs = inputs.view(-1)
        targets = targets.view(-1)

        intersection = (inputs * targets).sum()
        dice_loss = 1 - (2.0 * intersection + smooth) / (
            inputs.sum() + targets.sum() + smooth
        )
        BCE = F.binary_cross_entropy(inputs, targets, reduction="mean")
        Dice_BCE = BCE + dice_loss

        return Dice_BCE


# with phk.new_impala_session() as s:
#     fpdf = s.query(f"""select {colsstring} from e2flt.engine where buno="{buno}" """).data_frame()

print("")
print(f"train_df.shape: {train_df.shape}")
normdata = (splitxy(train_df)[0].sum() / train_df.shape[0]).values

# In[3]:

eval_data = {}
eval_score = {}

torch.save(normdata, "norm_data.torch")

load_checkpoint_sequence = [True, False]

if os.path.exists(checkpointfile):
    print("checkpointfile: file exists")
else:
    print("checkpointfile: file does not exist")
    load_checkpoint_sequence = [False, False]

# for load_checkpoint in [True, False]:
for load_checkpoint in load_checkpoint_sequence:
    ilr = 1e-3
    with torch.device(device):
        r = build_model(len(cols), n_classes)
        optim = torch.optim.NAdam(r.parameters(), lr=ilr)
        # criteria = torch.nn.NLLLoss(reduction="sum")
        criteria = DiceBCELoss()
        # ds = sdr_torch.CacheDataset(sdr_torch.SDRTableDataSet("e2flt.engine",["flight_year_month","flight_package_name","engine_pos"],columns,'date_and_time',ttp_dict),cachedir="/home/cdsw/.cache/dscache_multicol")
        # sampler = sdr_torch.SDRTableSampler(partitions,weights,length=1000)
        # sampler_val = sdr_torch.ValidationSampler(partitions_val)
        # dl = DataLoader(ds,sampler=sampler,num_workers=4,prefetch_factor=4,persistent_workers=True)

    if load_checkpoint:
        with open(checkpointfile, "r") as fh:
            checkpoint_meta = json.load(fh)
        print(f"loading checkpoint from {checkpoint_meta['file']}")
        state = torch.load(checkpoint_meta["file"])
        normdata = torch.load(checkpoint_meta["norm_data"])
        r.load_state_dict(state["model_state"])
    else:
        normdata = torch.load("norm_data.torch")
        # print("")
        # print(
        #     f"type(normdata): {type(normdata)} normdata.shape:{normdata.shape} normdata: {normdata}"
        # )

        # Convert the array to float
        normdata = normdata.astype(np.float64)

        print("")
        print(
            f"type(normdata): {type(normdata)} normdata.shape:{normdata.shape} normdata: {normdata}"
        )

        # Convert the NumPy array to a PyTorch tensor
        normdata = torch.from_numpy(normdata)

        # exit()

    results = []
    vresults = []
    out_files = []

    ilr = 1e-3
    loopcount = 0
    batch_size = 32
    batch_loss = 0
    batch_elements = 0
    optim.zero_grad()
    normtensor = torch.as_tensor(normdata, dtype=device_data_type)[None, None, :].to(
        device
    )
    noisefactor = 0.1

    # exit()

    # while True:
    print("\nstarting")

    start_time = time.time()

    # collect_dataset(train_df, "train_df_2.csv")
    # exit()

    try:
        with torch.device(device):
            normal = Normal(
                torch.tensor(0.0).to(device=torch.device(device)),
                torch.tensor(3.0).to(device=torch.device(device)),
            )
            count = 0
            while True:
                train_batch = random.choices(group_labels, group_weights, k=100)
                # print("")
                # print("train_batch")
                # print(f" count: {count} train_batch {train_batch}")
                count += 1

                for name, label in train_batch:  # label not used
                    gdata = groupdata[name]

                    # print(f"\ngdata.shape: {gdata.shape}")
                    # print(f"\ngdata: {gdata}")
                    # exit()

                    clr = ilr * math.exp(-len(results) / 10000)

                    # print(f"\nilr: {ilr} clr: {clr} len(results): {len(results)}")
                    # exit()

                    for g in optim.param_groups:
                        g["lr"] = clr

                    try:
                        data, target = splitxy(gdata)

                        # print(f"\ndata.shape: {data.shape}")
                        # print(f"\ndata: {data}")
                        # exit()

                        # print(f"\ntarget.shape: {target.shape}")
                        # print(f"\ntarget: {target}")
                        # exit()

                        if data.shape[0] < min_data_rows:
                            raise Exception(
                                "too short flight made it into training loop, check preprocessing"
                            )
                            continue
                        # add noise
                        data = (
                            torch.as_tensor(data.values, dtype=device_data_type).to(
                                device
                            )[None, :, :]
                            / normtensor
                        )

                        cnoise = normal.sample(sample_shape=data.shape) * max(
                            0.01,
                            noisefactor * ((math.sin(len(results) * 3.14 / 1000) ** 2)),
                        )

                        data = data + cnoise

                        out = r.forward(data.to(torch.float))
                        target = torch.as_tensor(
                            [ohe(target.iloc[0], n_classes)], dtype=torch.float
                        )
                        loss = criteria(out, target)

                        batch_loss += loss
                        batch_elements += 1

                        if batch_elements == batch_size:

                            batch_loss.backward()

                            optim.step()
                            optim.zero_grad()

                            batch_elements = 0
                            batch_loss = 0

                        results.append(
                            [
                                loss.detach().cpu().item(),
                                target.detach().cpu().numpy(),
                                out.detach().cpu().numpy(),
                            ]
                        )

                    except Exception as e:
                        # dh4.update(f"Continuing after Exception {e}")
                        print(f"Exception: {e}")
                        # traceback.print_tb(sys.exc_info()[2])
                        raise e
                        exit()

                # print("")
                # print("stop")
                # exit()

                n_val_flights = 0
                val_result = []
                vresults.append(val_result)
                # collect_dataset(val_df, "val_df_2.csv")
                # exit()
                for name, gdata in val_df.groupby("flight_package_name"):
                    try:
                        data, target = splitxy(gdata)
                        if data.shape[0] < 32:

                            raise Exception(
                                "too short flight made it into validation loop, check preprocessing"
                            )
                            continue
                        n_val_flights += 1
                        with torch.inference_mode():
                            data = (
                                torch.as_tensor(data.values, dtype=device_data_type).to(
                                    device
                                )[None, :, :]
                                / normtensor
                            )
                            out = r.forward(data.to(device).to(torch.float))
                            target = torch.as_tensor(
                                [ohe(target.iloc[0], n_classes)], dtype=torch.float
                            )
                            loss = criteria(out, target)
                            val_result.append(
                                [
                                    loss.detach().cpu().item(),
                                    target.detach().cpu().numpy(),
                                    out.detach().cpu().numpy(),
                                    name,
                                ]
                            )
                    except Exception as e:
                        print(e)

                # print(f"\n n_val_flights: {n_val_flights}")

                accs = []  # not used
                ppvs = []
                misss = []
                for val_result in vresults:
                    cm = confusion_matrix(
                        [np.argmax(x[1]) for x in val_result],
                        [np.argmax(x[2]) for x in val_result],
                        labels=range(n_classes),
                    )

                    # print("\ncm:")
                    # print(cm)
                    # exit()

                    acc = []
                    cut = []
                    ppv = []
                    miss = []
                    for t in range(len(_boundaries) + 1):
                        scm = np.asarray(
                            [
                                [sum(cm[:t, :t].flatten()), sum(cm[:t, t:].flatten())],
                                [sum(cm[t:, :t].flatten()), sum(cm[t:, t:].flatten())],
                            ]
                        )

                        # print(f"\nt: {t} scm:")
                        # print(scm)
                        # exit()

                        ppv.append(scm[0, 0] / sum(scm[:, 0]))
                        miss.append(scm[0, 1] / sum(scm[0, :]))
                        acc.append((scm[0, 0] + scm[1, 1]) / sum(scm.flatten()))  # n.u.
                        cut.append([0, *_boundaries][t])

                    # exit()

                    ppvs.append(ppv)
                    misss.append(miss)
                    accs.append(acc)  # not used

                scores = []
                for i in range(len(cut)):
                    scores.append([p[i] - m[i] for m, p in zip(misss, ppvs)])

                validation_window = 100
                warmup_steps = 50

                eval_scores = np.asarray(scores[1])
                eval_scores[np.isnan(eval_scores)] = -1
                eval_scores[:warmup_steps] = -1

                # plt.close()

                os.makedirs("./checkpoints", exist_ok=True)
                outfile = f"checkpoints/iter{len(vresults)}.torch"
                torch.save(
                    {
                        "model_state": r.state_dict(),
                        "optimizer_state": optim.state_dict(),
                        "results": results,
                        "vresults": vresults,
                    },
                    outfile,
                )

                out_files.append(outfile)

                if len(eval_scores) > validation_window and all(
                    (eval_scores[-validation_window:] <= max(eval_scores))
                ):

                    end_time = time.time()
                    print(
                        f"done!  \nprocess time: {(end_time - start_time)/60} minutes loopcount: {loopcount} count: {count} \n"
                    )

                    best_iter = np.argmax(eval_scores)
                    best_file = out_files[best_iter]

                    print(
                        f"Best model: {best_file}\nValidation Score: {eval_scores[best_iter]} \n"
                    )

                    state = torch.load(best_file)
                    r.load_state_dict(state["model_state"])

                    test_results = []

                    # collect_dataset(test_df, "test_df_2.csv")
                    # exit()

                    for name, gdata in test_df.groupby("flight_package_name"):
                        try:
                            data, target = splitxy(gdata)
                            if data.shape[0] < 32:
                                continue
                            with torch.inference_mode():

                                data = (
                                    torch.as_tensor(
                                        data.values, dtype=device_data_type
                                    ).to(device)[None, :, :]
                                    / normtensor
                                )

                                # fpn,pos,ttp = sdf.sample(1)[['flight_package_name','engine_pos','ttp']].values.tolist()[0]

                                # with phk.new_impala_session() as s:
                                # data = s.query(f"""select pptmcmd from e2flt.engine where flight_year_month="{fpn[7:13]}" and flight_package_name="{fpn}" and engine_pos="{pos}" order by date_and_time""").data_frame()

                                out = r.forward(data.to(device).to(torch.float))

                                # target = int(ttp < ttp_cut and ttp >= 0)
                                # target = ohe(bandify(ttp),n_classes)
                                target = torch.as_tensor(
                                    [ohe(target.iloc[0], n_classes)],
                                    dtype=torch.float,
                                )

                                loss = criteria(out, target)

                                test_results.append(
                                    [
                                        loss.detach().cpu().item(),
                                        target.detach().cpu().numpy(),
                                        out.detach().cpu().numpy(),
                                        name,
                                    ]
                                )
                                # if len(test_result) % 10 == 0 :
                                #     vdh.update((test_result[-1],len(test_result)))

                        except Exception:
                            pass

                    cm = confusion_matrix(
                        [np.argmax(x[1]) for x in test_results],
                        [np.argmax(x[2]) for x in test_results],
                        labels=range(n_classes),
                    )
                    cut = []
                    ppv = []
                    miss = []
                    for t in range(len(_boundaries) + 1):
                        scm = np.asarray(
                            [
                                [sum(cm[:t, :t].flatten()), sum(cm[:t, t:].flatten())],
                                [sum(cm[t:, :t].flatten()), sum(cm[t:, t:].flatten())],
                            ]
                        )
                        ppv.append(scm[0, 0] / sum(scm[:, 0]))
                        miss.append(scm[0, 1] / sum(scm[0, :]))
                        cut.append([0, *_boundaries][t])
                    print(
                        f"Test PPV:{ppv[1]}\nTest Miss:{miss[1]}\nTest Score:{ppv[1] - miss[1]}\nCut (hours):{cut[1]/60}\n"
                    )
                    break
                loopcount += 1
                # if loopcount % 10 == 0:

    except Exception as e:
        print(f"Exception {e}")
        raise e
        exit()

    test_result_df = pd.DataFrame(
        test_results, columns=["loss", "label", "prediction", "flight_package_name"]
    )

    test_result_df["buno"] = test_result_df["flight_package_name"].apply(
        lambda x: parse_flight_package_name(x)[0]
    )
    test_result_df["fp_date"] = test_result_df["flight_package_name"].apply(
        lambda x: parse_flight_package_name(x)[1]
    )
    test_result_df["label_class"] = test_result_df["label"].apply(np.argmax)
    test_result_df["prediction_class"] = test_result_df["prediction"].apply(np.argmax)
    test_result_df = test_result_df.set_index("flight_package_name")

    test_result_df["ttf"] = test_df.groupby("flight_package_name")["ttf"].min()

    test_failure_df = (
        test_result_df[test_result_df["ttf"] == 0][["fp_date", "buno", "ttf"]]
        .reset_index()
        .sort_values("fp_date")
    )
    test_failure_df["next_failure_date"] = test_failure_df["fp_date"]
    mtestdf = pd.merge_asof(
        test_result_df.reset_index().sort_values("fp_date"),
        test_failure_df,
        on="fp_date",
        by="buno",
        suffixes=("", "_failure"),
        direction="forward",
    )

    hits = []
    misses = []
    days = 30
    for buno, gdf in mtestdf.groupby("buno"):
        for r in gdf[gdf.prediction_class == 0].itertuples():
            # print(buno)
            dt_before_failure = (
                gdf[(gdf.ttf == 0) & (gdf.fp_date > r.fp_date)]["fp_date"].min()
                - r.fp_date
            )
            if dt_before_failure < pd.Timedelta(days=days):
                hits.append((buno, r.flight_package_name))
            else:
                misses.append((buno, r.flight_package_name))

    ppv_real_time = len(hits) / (len(hits) + len(misses))

    print(f"PPV (real time {days} days): {ppv_real_time}")

    hits = []
    misses = []

    for buno, gdf in mtestdf.groupby("buno"):
        for r in gdf[gdf.ttf == 0].itertuples():
            # print(buno)
            dt_before_failure = (
                r.fp_date
                - gdf[(gdf.prediction_class == 0) & (gdf.fp_date < r.fp_date)][
                    "fp_date"
                ].max()
            )

            if dt_before_failure < pd.Timedelta(days=days):
                hits.append((buno, r.flight_package_name))
            else:
                misses.append((buno, r.flight_package_name))

    miss_rate_real_time = len(misses) / (len(hits) + len(misses))

    print(f"Miss Rate (real time {days} days): {miss_rate_real_time}")

    id_time = datetime.datetime.now().isoformat()
    id_time_fname = re.sub("[\.\-:_T]", "_", id_time)

    best_file_ts = f"./best_iteration_state_{id_time_fname}.torch"
    shutil.copyfile(best_file, best_file_ts)
    norm_data_ts = f"./norm_data_{id_time_fname}.torch"
    shutil.copyfile("norm_data.torch", norm_data_ts)

    metafile = f"./model_meta_{id_time_fname}.json"
    metadata = {
        "metafile": metafile,
        "file": best_file_ts,
        "norm_data": norm_data_ts,
        "miss_rate_real_time": miss_rate_real_time,
        "ppv_real_time": ppv_real_time,
        "test_miss": miss[1],
        "test_ppv": ppv[1],
        "operating_hours_threshold": cut[1] / 60,
        "model_id": id_time,
    }
    with open(metafile, "w") as fh:
        json.dump(metadata, fh, indent=4)

    eval_data[load_checkpoint] = metadata
    eval_score[load_checkpoint] = ppv_real_time - miss_rate_real_time

best_ix = max(eval_score.keys(), key=lambda x: eval_score[x])
best_metadata = eval_data[best_ix]


# quality gate
if (
    best_metadata["ppv_real_time"] > 0.50
    and best_metadata["miss_rate_real_time"] < 0.20
):
    # deploy to inference
    print("\nQuality gate met, copying result to rpcs_inference \n")

    shutil.copyfile(
        best_metadata["file"], "../rpcs_inference/best_iteration_state.torch"
    )
    shutil.copyfile(best_metadata["norm_data"], "../rpcs_inference/norm_data.torch")
    shutil.copyfile(best_metadata["metafile"], "../rpcs_inference/model_meta.json"),

    shutil.copyfile(best_metadata["metafile"], checkpointfile)
else:
    print("\n Quality gate not met.\n")
