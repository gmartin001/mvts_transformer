#!/usr/bin/env python
# coding: utf-8

# In[2]:


import datetime
import json
import math
import os
import random
import re
import shutil
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import phk
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix

warnings.simplefilter("ignore")

checkpointfile = "./checkpoint.json"

os.system("ldconfig")

from torch.multiprocessing import set_start_method

try:
    set_start_method("spawn")
except RuntimeError:
    pass

import torch
import torch.nn as nn
import torch.random
from torch.distributions import Normal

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

with phk.new_hive_session() as s:
    df = s.query(q).data_frame()

df = df.drop_duplicates()

with phk.new_impala_session() as s:
    bit_df = s.query(
        "select * from e2flt.mission_systems where bit_code in (26320,26321)"
    ).data_frame()

fp_list = sorted(bit_df.flight_package_name.unique())

with phk.new_impala_session() as s:
    rcdf = s.query(
        "select buno,flight_package_name,count(*) as rowcount from e2flt.mission_systems_rpcs group by buno, flight_package_name"
    ).data_frame()

rcdfi = rcdf.set_index(["buno", "flight_package_name"])
crc = rcdfi["rowcount"].sort_index().groupby("buno").expanding().sum()
crc = crc.droplevel(0)
crc.name = "crc"
rcdfi["crc"] = crc

bit_df["buno"] = bit_df["flight_package_name"].apply(lambda x: x[:6])

fbit_df = bit_df  # [bit_df.is_ground_mode==False]

mdf = pd.merge(rcdfi, fbit_df, on=["buno", "flight_package_name"], how="left")


lbitc = mdf[mdf.bit_code == 26320].copy()
lbitc["bit_crc"] = lbitc.crc
mlbitc = pd.merge_asof(
    lbitc.sort_values("date_and_time"),
    df[["date_and_time", "flight_package_name", "pri_hi_pre"]].sort_values(
        "date_and_time"
    ),
    on="date_and_time",
    by="flight_package_name",
)
lbitc = mlbitc[mlbitc["pri_hi_pre"] > 10].copy()

# merge rows with ppf back in by buno on nearset seh
ttf_df = pd.merge_asof(
    mdf.sort_values(["crc"]),
    lbitc[["buno", "crc", "bit_crc"]].sort_values("crc"),
    on=["crc"],
    by=["buno"],
    direction="forward",
    suffixes=("", "_bit"),
)

# time to ppf
ttf_df["ttf"] = ttf_df.bit_crc - ttf_df.crc
ttf_df["flight_year_month"] = ttf_df.flight_package_name.apply(lambda x: x[7:13])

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
cutdate = maxdate - datetime.timedelta(days=730)
valcutdate = maxdate - datetime.timedelta(days=365)
train_flag = fmdf.flight_date < cutdate
val_flag = fmdf.flight_date < valcutdate


_boundaries = np.asarray([10]) * 60
n_classes = len(_boundaries) + 1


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

device = torch.device("cuda")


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

cols = ["hum_b", "sec_hi_pre", "h_temp", "d_pres", "hum_a", "man_pre", "pri_hi_pre"]


def splitxy(df):
    return df[cols], df["label"]


group_labels = [
    (name, data["label"].iloc[0])
    for name, data in train_df.groupby("flight_package_name")
]

train_label_counts = Counter([x[1] for x in group_labels])
train_label_weights = {k: 10000 / v for k, v in train_label_counts.items()}

group_weights = [train_label_weights[x[1]] for x in group_labels]

groupdata = {
    name: data.sort_values("date_and_time")
    for name, data in train_df.groupby("flight_package_name")
}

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


normdata = (splitxy(train_df)[0].sum() / train_df.shape[0]).values


# In[3]:

eval_data = {}

eval_score = {}
torch.save(normdata, "norm_data.torch")
for load_checkpoint in [True, False]:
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

    results = []
    vresults = []
    out_files = []

    ilr = 1e-3
    loopcount = 0
    batch_size = 32
    batch_loss = 0
    batch_elements = 0
    optim.zero_grad()
    normtensor = torch.as_tensor(normdata)[None, None, :].to(device)
    noisefactor = 0.1

    # while True:
    print("starting")
    try:
        with torch.device(device):
            normal = Normal(
                torch.tensor(0.0).to(device=torch.device(device)),
                torch.tensor(3.0).to(device=torch.device(device)),
            )
            while True:
                train_batch = random.choices(group_labels, group_weights, k=100)
                for name, label in train_batch:
                    gdata = groupdata[name]
                    clr = ilr * math.exp(-len(results) / 10000)
                    for g in optim.param_groups:
                        g["lr"] = clr
                    try:
                        data, target = splitxy(gdata)
                        if data.shape[0] < min_data_rows:
                            raise Exception(
                                "too short flight made it into training loop, check preprocessing"
                            )
                            continue
                        # add noise
                        data = (
                            torch.as_tensor(data.values).to(device)[None, :, :]
                            / normtensor
                        )

                        cnoise = normal.sample(sample_shape=data.shape) * max(
                            0.01,
                            noisefactor * ((math.sin(len(results) * 3.14 / 1000) ** 2)),
                        )

                        data = data + cnoise

                        out = r.forward(data.to(torch.float))
                        target = torch.as_tensor([ohe(target.iloc[0], n_classes)])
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
                        print(e)
                        # traceback.print_tb(sys.exc_info()[2])
                        # raise e

                n_val_flights = 0
                val_result = []
                vresults.append(val_result)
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
                                torch.as_tensor(data.values).to(device)[None, :, :]
                                / normtensor
                            )
                            out = r.forward(data.to(device).to(torch.float))
                            target = torch.as_tensor([ohe(target.iloc[0], n_classes)])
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

                accs = []
                ppvs = []
                misss = []
                for val_result in vresults:
                    cm = confusion_matrix(
                        [np.argmax(x[1]) for x in val_result],
                        [np.argmax(x[2]) for x in val_result],
                        labels=range(n_classes),
                    )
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
                        ppv.append(scm[0, 0] / sum(scm[:, 0]))
                        miss.append(scm[0, 1] / sum(scm[0, :]))
                        acc.append((scm[0, 0] + scm[1, 1]) / sum(scm.flatten()))
                        cut.append([0, *_boundaries][t])
                    ppvs.append(ppv)
                    misss.append(miss)
                    accs.append(acc)

                scores = []
                for i in range(len(cut)):
                    scores.append([p[i] - m[i] for m, p in zip(misss, ppvs)])

                validation_window = 100
                warmup_steps = 50

                eval_scores = np.asarray(scores[1])
                eval_scores[np.isnan(eval_scores)] = -1
                eval_scores[:warmup_steps] = -1
                plt.close()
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
                    print("done!")
                    best_iter = np.argmax(eval_scores)
                    best_file = out_files[best_iter]
                    print(
                        f"Best model: {best_file}\nValidation Score: {eval_scores[best_iter]}"
                    )
                    state = torch.load(best_file)
                    r.load_state_dict(state["model_state"])
                    test_results = []
                    for name, gdata in test_df.groupby("flight_package_name"):
                        try:
                            data, target = splitxy(gdata)
                            if data.shape[0] < 32:
                                continue
                            with torch.inference_mode():

                                data = (
                                    torch.as_tensor(data.values).to(device)[None, :, :]
                                    / normtensor
                                )

                                # fpn,pos,ttp = sdf.sample(1)[['flight_package_name','engine_pos','ttp']].values.tolist()[0]

                                # with phk.new_impala_session() as s:
                                # data = s.query(f"""select pptmcmd from e2flt.engine where flight_year_month="{fpn[7:13]}" and flight_package_name="{fpn}" and engine_pos="{pos}" order by date_and_time""").data_frame()

                                out = r.forward(data.to(device).to(torch.float))

                                # target = int(ttp < ttp_cut and ttp >= 0)
                                # target = ohe(bandify(ttp),n_classes)
                                target = torch.as_tensor(
                                    [ohe(target.iloc[0], n_classes)]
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
                        f"Test Miss:{miss[1]}\nTest PPV:{ppv[1]}\nTest Score:{ppv[1] - miss[1]}\nCut (hours):{cut[1]/60}"
                    )
                    break
                # loopcount += 1
                # if loopcount % 10 == 0:

    except Exception as e:
        print(f"Exception {e}")
        raise e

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

            if dt_before_failure < pd.Timedelta(days=30):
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
        json.dump(metadata, fh)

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
    print("Quality gate met, copying result to rpcs_inference")
    shutil.copyfile(
        best_metadata["file"], "../rpcs_inference/best_iteration_state.torch"
    )
    shutil.copyfile(best_metadata["norm_data"], "../rpcs_inference/norm_data.torch")
    shutil.copyfile(best_metadata["metafile"], "../rpcs_inference/model_meta.json"),

    shutil.copyfile(best_metadata["metafile"], checkpointfile)
else:
    print("Quality gate not met.")
