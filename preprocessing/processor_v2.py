import os
import json
import pandas as pd
import numpy as np
from multiprocessing import Pool

from preprocessing.task import Task

# Self-contained version of processor.py (same CSV + metadata.json output, so loader.py is unchanged) with the data protocol of
# Weytjens & De Weerdt (2021) as applied by SuTraN (Wuyts et al.): chronological outliers, duplicates, duration cap, preferred
# temporal split (crossing cases go to test), and a case-length cap after the split. Weytjens' end-of-dataset debiasing is
# omitted, as in SuTraN (the logs have no incomplete cases).


def end_before_month(df, end_month):
    """Weytjens: drops cases whose last event is in a month after end_month ("YYYY-MM")."""
    last_month = df.groupby("case:concept:name")["time:timestamp"].transform("max").dt.strftime("%Y-%m")
    return df[last_month <= end_month]


def start_from_month(df, start_month):
    """Weytjens: drops cases whose first event is in a month before start_month ("YYYY-MM")."""
    first_month = df.groupby("case:concept:name")["time:timestamp"].transform("min").dt.strftime("%Y-%m")
    return df[first_month >= start_month]


def case_durations_days(df):
    """Duration in days of each case."""
    span = df.groupby("case:concept:name")["time:timestamp"].agg(["min", "max"])
    return (span["max"] - span["min"]).dt.total_seconds() / 86400


def limited_duration(df, max_days):
    """Weytjens/SuTraN: drops cases whose duration exceeds max_days."""
    days = case_durations_days(df)
    keep = days.index[(days <= max_days * 1.00000000001).to_numpy()]
    return df[df["case:concept:name"].isin(keep)]


def preferred_split(df, test_share):
    """SuTraN's preferred split: cut = start of the case at the (1 - test_share) position (cases sorted by start);
    train = cases ending before the cut; test = all the others (crossing cases included).
    Returns train ids, test ids, the cut, and the ids of the crossing cases."""
    span = df.groupby("case:concept:name")["time:timestamp"].agg(["min", "max"]).sort_values("min", kind = "mergesort")
    cut = span["min"].iloc[int(len(span) * (1 - test_share))]
    train_ids = span.index[(span["max"] < cut).to_numpy()].to_numpy()
    test_ids = span.index[(span["max"] >= cut).to_numpy()].to_numpy()
    crossing_ids = span.index[((span["min"] < cut) & (span["max"] >= cut)).to_numpy()].to_numpy()
    return train_ids, test_ids, cut, crossing_ids


def first_valid_prefix(df, crossing_ids, cut):
    """SuTraN: for each crossing case, the 0-based index of its first event after the cut; test prefixes ending before it
    contain no event after the cut and are discarded."""
    sub = df[df["case:concept:name"].isin(crossing_ids)]
    return {case: int(np.argmax((times > cut).to_numpy())) for case, times in sub.groupby("case:concept:name", sort = False)["time:timestamp"]}


class MultiLogsDataProcessor:
    def __init__(self, name, filepath, core_columns, extra_cat_columns = None, extra_num_columns = None, case_cat_columns = None,
                case_num_columns = None, dir_path = "./datasets/processed", pool = 1):
        """Provides support for processing raw logs.
        Args:
            name: str: Dataset name
            filepath: str: Path to raw logs dataset
            core_columns: list: [case id, activity, timestamp] column names
            extra_cat_columns: list: categorical event attributes [multimodal]
            extra_num_columns: list: numerical event attributes [multimodal]
            case_cat_columns: list: categorical case attributes, repeated in every event [multimodal-sutran]
            case_num_columns: list: numerical case attributes, repeated in every event [multimodal-sutran]
            dir_path:  str: Path to directory for saving the processed dataset
            pool: Number of CPUs (processes) to be used for data processing
        """
        self._name = name
        self._filepath = filepath

        self._core_columns = core_columns
        self._extra_cat_columns = list(extra_cat_columns or [])
        self._extra_num_columns = list(extra_num_columns or [])
        self._case_cat_columns = list(case_cat_columns or [])
        self._case_num_columns = list(case_num_columns or [])

        self._variable_level = {col: "event" for col in self._extra_cat_columns + self._extra_num_columns}
        self._variable_level.update({col: "case" for col in self._case_cat_columns + self._case_num_columns})
        self._all_cat_columns = self._extra_cat_columns + self._case_cat_columns
        self._all_num_columns = self._extra_num_columns + self._case_num_columns
        self._extra_columns = self._all_cat_columns + self._all_num_columns
        self._all_columns = list(dict.fromkeys(core_columns + self._extra_columns))
        self._extra_out_columns = [f"prefix_{col}" for col in self._extra_columns]
        self._dir_path = dir_path
        self._first_valid_k = {}

        if not os.path.exists(f"{dir_path}/{self._name}/processed_multi"):
            os.makedirs(f"{dir_path}/{self._name}/processed_multi")
        self._dir_path = f"{self._dir_path}/{self._name}/processed_multi"
        self._pool = pool

    def _load_df(self, sort_temporally = False):
        """Reads the raw CSV, renames the core columns, cleans the categorical ones, optionally sorts by
        timestamp, propagates case-level columns to every event, and coerces the numerical ones."""
        df = pd.read_csv(self._filepath)
        df = df[self._all_columns]
        df = df.rename(columns = {self._core_columns[0]: "case:concept:name", self._core_columns[1]: "concept:name", self._core_columns[2]: "time:timestamp"})
        df["concept:name"] = df["concept:name"].str.lower().str.replace(" ", "-")
        df["time:timestamp"] = pd.to_datetime(df["time:timestamp"], format="mixed")

        for col in self._all_cat_columns:
            df[col] = df[col].fillna("[missing]").astype(str).str.lower().str.replace(" ", "-")
        if sort_temporally:
            df.sort_values(by = ["time:timestamp"], kind = "mergesort", inplace = True)

        df["time:timestamp"] = df["time:timestamp"].dt.floor("s")

        first_events = df.drop_duplicates("case:concept:name").set_index("case:concept:name")
        for col in self._case_cat_columns + self._case_num_columns:
            df[col] = df["case:concept:name"].map(first_events[col])

        for col in self._all_num_columns:
            df[col] = pd.to_numeric(df[col], errors = "coerce")
        return df

    def _extract_logs_metadata(self, df, train_list):
        """Builds the vocabularies and numerical stats from the train cases only, and writes them to metadata.json."""
        train_df = df[df["case:concept:name"].isin(train_list)]
        activities = list(train_df["concept:name"].unique())
        coded_activity = {"x_act_dict": {"[PAD]": 0, **{a: i + 1 for i, a in enumerate(activities)}}}

        train_targets = train_df[train_df.groupby("case:concept:name").cumcount() > 0]["concept:name"].unique()
        coded_activity["y_act_dict"] = dict(zip(train_targets, range(len(train_targets))))

        coded_activity["extra_dicts"] = {}

        for col in self._all_cat_columns:
            values = list(train_df[col].unique())
            cat_keys = ["[PAD]"] + values
            coded_activity["extra_dicts"][col] = dict(zip(cat_keys, range(len(cat_keys))))

        def _stats(values):
            vmin, vmax = float(values.min()), float(values.max())
            return [vmin, vmax if vmax > vmin else vmin + 1.0]

        coded_activity["extra_num_columns"] = self._all_num_columns
        coded_activity["extra_num_stats"] = {col: _stats(train_df[col]) for col in self._all_num_columns}
        coded_activity["time_unit"] = "seconds"
        coded_activity["variable_level"] = self._variable_level
        coded_json = json.dumps(coded_activity)
        with open(f"{self._dir_path}/metadata.json", "w") as metadata_file:
            metadata_file.write(coded_json)

    def _time_feature_sequences(self, times):
        """For each event of the case: time from the case start and time from the previous event (0 for the first), in seconds."""
        dts = times
        seqs = {"time_from_start": [], "time_from_previous_event": []}
        for i, t in enumerate(dts):
            seqs["time_from_start"].append(str((t - dts[0]).total_seconds()))
            seqs["time_from_previous_event"].append(str((t - dts[i-1]).total_seconds() if i > 0 else 0.0))
        return seqs

    def _run_cases(self, rows_fn, df):
        """Runs rows_fn over blocks of whole cases (a case is never split between workers), keeps the original case order,
        and drops the test prefixes of crossing cases that end before the cut (see first_valid_prefix)."""
        subs = [sub for _, sub in df.groupby("case:concept:name", sort = False)]
        n_blocks = max(1, min(self._pool, len(subs)))
        if n_blocks == 1:
            rows = rows_fn(subs)
        else:
            bounds = np.linspace(0, len(subs), n_blocks + 1).astype(int)
            blocks = [subs[bounds[i]:bounds[i + 1]] for i in range(n_blocks)]
            with Pool(processes = n_blocks) as pool:
                rows = pd.concat(pool.map(rows_fn, blocks), ignore_index = True)
        first = rows["case_id"].map(self._first_valid_k).fillna(0)
        return rows[rows["k"] >= first]

    TIME_OUT = ["prefix_time_from_start", "prefix_time_from_previous_event"]

    def _next_activity_rows(self, subs):
        """Builds one row per prefix of each case (every position except the last, which has no next
        activity): the growing prefix of activity/temporal/extra columns, with the next activity as target."""
        cols = ["case_id", "k", "prefix_Activity"] + self.TIME_OUT + self._extra_out_columns + ["next_act"]
        rows = []
        for sub in subs:
            case = sub["case:concept:name"].iloc[0]
            act = sub["concept:name"].to_list()
            time = sub["time:timestamp"].to_list()
            tf_seq = self._time_feature_sequences(time)
            extra = {col: [str(v) for v in sub[col].to_list()] for col in self._extra_columns}
            for i in range(len(act) - 1):
                row = {"case_id": case, "k": i, "prefix_Activity": act[0] if i == 0 else " ".join(act[:i+1])}
                for name, values in tf_seq.items():
                    row[f"prefix_{name}"] = " ".join(values[:i+1])
                for col in self._extra_columns:
                    row[f"prefix_{col}"] = extra[col][0] if i == 0 else " ".join(extra[col][:i+1])
                row["next_act"] = act[i+1]
                rows.append(row)
        return pd.DataFrame(rows, columns = cols)

    def _process_next_activity(self, df, train_list, test_list):
        """Runs _next_activity_rows over all cases, then splits the result into train/test by case_id and writes each to its CSV."""
        processed_df = self._run_cases(self._next_activity_rows, df)
        train_df = processed_df[processed_df["case_id"].isin(train_list)]
        test_df = processed_df[processed_df["case_id"].isin(test_list)]
        train_df.to_csv(f"{self._dir_path}/{Task.NEXT_ACTIVITY.value}_train.csv", index = False)
        test_df.to_csv(f"{self._dir_path}/{Task.NEXT_ACTIVITY.value}_test.csv", index = False)

    def _remaining_time_rows(self, subs):
        """Builds one row per prefix of each case (every position, including the last): the growing prefix of
        activity/temporal/extra columns, with the remaining time in seconds as target."""
        cols = ["case_id", "k", "prefix_Activity"] + self.TIME_OUT + self._extra_out_columns + ["remaining_time_seconds"]
        rows = []
        for sub in subs:
            case = sub["case:concept:name"].iloc[0]
            act = sub["concept:name"].to_list()
            time = sub["time:timestamp"].to_list()
            tf_seq = self._time_feature_sequences(time)
            extra = {col: [str(v) for v in sub[col].to_list()] for col in self._extra_columns}
            for i in range(0, len(act)):
                ttc = time[-1] - time[i]
                row = {"case_id": case, "k": i, "prefix_Activity": act[0] if i == 0 else " ".join(act[:i+1])}
                for name, values in tf_seq.items():
                    row[f"prefix_{name}"] = " ".join(values[:i+1])
                for col in self._extra_columns:
                    row[f"prefix_{col}"] = extra[col][0] if i == 0 else " ".join(extra[col][:i+1])
                row["remaining_time_seconds"] = str(ttc.total_seconds())
                rows.append(row)
        return pd.DataFrame(rows, columns = cols)

    def _process_remaining_time(self, df, train_list, test_list):
        """Runs _remaining_time_rows over all cases, drops the zero-remaining-time rows, then splits the result into train/test by case_id and writes each to its CSV."""
        processed_df = self._run_cases(self._remaining_time_rows, df)
        processed_df = processed_df[pd.to_numeric(processed_df["remaining_time_seconds"]) != 0]
        train_remaining_time = processed_df[processed_df["case_id"].isin(train_list)]
        test_remaining_time = processed_df[processed_df["case_id"].isin(test_list)]
        train_remaining_time.to_csv(f"{self._dir_path}/{Task.REMAINING_TIME.value}_train.csv", index = False)
        test_remaining_time.to_csv(f"{self._dir_path}/{Task.REMAINING_TIME.value}_test.csv", index = False)

    def process_logs(self, task, test_share = 0.20, duration_quantile = 0.96, max_days = None, length_percentile = 98.5,
                     max_events = None, start_month = None, end_month = None):
        """Loads the log, applies the Weytjens/SuTraN protocol, and writes the processed train/test CSVs, metadata.json and
        preprocessing_report.json for the given task.
        Args:
            task: Task: NEXT_ACTIVITY or REMAINING_TIME
            test_share: float: share of cases (by start) that defines the cut; SuTraN uses 0.25
            duration_quantile: float: cases longer in time than this quantile of the durations are dropped; ignored if max_days is given
            max_days: float: explicit duration cap in days (e.g. Weytjens' per-log values)
            length_percentile: float: cases with more events than this percentile of case lengths are dropped, after the split; ignored if max_events is given
            max_events: int: explicit cap on events per case
            start_month, end_month: str: "YYYY-MM"; cases outside this range are dropped (chronological outliers, Weytjens)
        """
        df = self._load_df(sort_temporally = True)
        report = {"cases_raw": int(df["case:concept:name"].nunique())}

        if start_month is not None:
            df = start_from_month(df, start_month)
        if end_month is not None:
            df = end_before_month(df, end_month)
        report["cases_after_dates"] = int(df["case:concept:name"].nunique())

        df = df.drop_duplicates(subset = self._all_columns)

        cap = max_days if max_days is not None else float(case_durations_days(df).quantile(duration_quantile))
        df = limited_duration(df, cap)
        report.update(duration_cap_days = cap, cases_after_duration = int(df["case:concept:name"].nunique()))

        sizes = df.groupby("case:concept:name").size()
        window = max_events if max_events is not None else int(np.percentile(sizes, length_percentile))
        train_ids, test_ids, cut, crossing_ids = preferred_split(df, test_share)
        train_ids = train_ids[(sizes[train_ids] <= window).to_numpy()]
        test_ids = test_ids[(sizes[test_ids] <= window).to_numpy()]
        crossing_ids = np.intersect1d(crossing_ids, test_ids)

        df = df[df["case:concept:name"].isin(np.concatenate([train_ids, test_ids]))]
        self._first_valid_k = first_valid_prefix(df, crossing_ids, cut)
        report.update(max_events = window, cut = str(cut), train_cases = len(train_ids), test_cases = len(test_ids),
                      test_crossing_cases = len(crossing_ids))
        print(f"[v2] {report}")

        self._extract_logs_metadata(df, train_ids)
        if task == Task.NEXT_ACTIVITY:
            self._process_next_activity(df, train_ids, test_ids)
        elif task == Task.REMAINING_TIME:
            self._process_remaining_time(df, train_ids, test_ids)
        else:
            raise ValueError("Invalid task.")
        with open(f"{self._dir_path}/preprocessing_report.json", "w") as report_file:
            json.dump(report, report_file, indent = 2)
