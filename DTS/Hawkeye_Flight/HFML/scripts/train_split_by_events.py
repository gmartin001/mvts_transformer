def train_test_split_by_events(df, target_column='risk_on', test_size=0.3, n_timesteps=1):
    """
    Split by percentage of labeled events in test set, with order preserved (train: rows < i_split, test: rows >= i_split)
    Input:
        * df (dataframe): timeseries containing features and labeled events 
        * target_column (str): dataframe target/label column name with values {0,1} where 1=target, 0=non-target
        * test_size (float): fraction [0,1] of labeled events to include in test set; (1-test_size) fraction will go into training set
        * n_timesteps (int): number of timesteps per subsequence for LSTM models, used to trim dataframe to required shape
            - Set `n_timesteps` to None or 1 if not applicable to your model
    Output: Return the row number to split on
    """
    # If n_timesteps > 1, trim the last few rows s.t. dataframe length is a multiple of n_timesteps
    if n_timesteps is not None and n_timesteps > 1:
        last_subsequence_row = np.arange(0, len(df), n_timesteps)[-1]
        df = df.iloc[:last_subsequence_row,:]
    # Get "risk on" and "risk off" transition indices
    n_rows = len(df)
    i_risk_on_transitions = np.where(df[target_column].astype(int).diff()==1)[0]
    i_risk_off_transitions = np.where(df[target_column].astype(int).diff()==-1)[0]
    n_risk_on_transitions = len(i_risk_on_transitions)
    n_risk_off_transitions = len(i_risk_off_transitions)
    # Get the last risk off transition before split s.t. test set contains the desired fraction of events 
    nth_risk_off_transition_before_split = int(np.clip(np.round(n_risk_off_transitions * (1-test_size)), 0, max(0, n_risk_off_transitions-1)))
    if n_risk_off_transitions == 0:
        # If no events, split by row count according to test_size fraction
        i_split = n_rows * (1-test_size)
    elif n_risk_off_transitions == 1:
        # If 1 event, it goes into train; adjust amount of data r.t. test_size (if appropriate)
        i_split = n_rows * (1-test_size)  # desired split
        if i_risk_off_transitions[0] > i_split:
            i_split = i_risk_off_transitions[0]  # adjusted split in case the 1 event occurs after the desired split
    elif n_risk_off_transitions == 2:
        # If 2 events, split with 1 event in train, 1 event in test
        if n_risk_on_transitions == n_risk_off_transitions and i_risk_on_transitions[0] < i_risk_off_transitions[0] and i_risk_on_transitions[1] < i_risk_off_transitions[1]:
            i_split = (i_risk_off_transitions[0] + i_risk_on_transitions[1]) / 2  # desired split with expected risk on/off transitions
        else:
            i_split = i_risk_off_transitions.mean()  # backup split using risk off transitions only (in case risk on/off transitions are unpaired)
    else:
        # If 3+ events, split at the event that most closely yields the desired fraction of events in the test set
        i_split = i_risk_off_transitions[nth_risk_off_transition_before_split]
    # Set limits on split index and convert to integer
    i_split = int(np.clip(i_split, 0, n_rows-1))
    return (i_split, i_risk_on_transitions, i_risk_off_transitions, n_risk_on_transitions, n_risk_off_transitions)