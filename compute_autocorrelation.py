from math import tau
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import mrestimator as mre
import json

import os
import sys

sys.path.append('../analyse_pigeons/')
import utils

import loading_utils

PATH_RESULTS = '../../results/2023/autocorrelation_timescales/'
FILTER_QUERY = ""
RANDOM_SAMPLE = None

MRE_SETTINGS = {
        "bin_size": 0.005,  # 5 ms
        "tmin": 0.,
        "tmax": 10.0,
    }



def compute_autocorrelation_timescales(spkt:list[float], cluster_id:str)-> None:

    if not os.path.exists(PATH_RESULTS):
        os.makedirs(PATH_RESULTS)

    fitfunctions = ['f_exponential','double_exp', 'exponential_offset', 'double_exp_osci', 'complex']
    results = utils.mre_wrapper(spkt, MRE_SETTINGS, fitfunctions, cluster_id)

    
    filename = os.path.join(PATH_RESULTS, cluster_id)
    with open(filename + ".json", 'w') as f:
        json.dump(results, f, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o), indent=2)


def main():
    idx = int(sys.argv[1])
    tau = 0.05
    dt = 0.005
    df, event_times, event_codes = loading_utils.load_data_2023(tau=tau, dt=dt)
    
    dataset = df.loc[idx, 'dataset']
  
    # White on black background
    # ~~~~~~~~~~~~~~~~~~~~~~~~~
    et = event_times[dataset]
    et = et[0][et[1]<=300] # Filter white dots on black background

    spike_times = df.loc[idx, 'spike_times']

    time_range = (et.min(), et.max())
    lower_bound = np.where(spike_times >= time_range[0])[0][0]
    upper_bound = np.where(spike_times <= time_range[1])[0][-1]

    spike_times_stim = df.loc[idx, 'spike_times'][lower_bound:upper_bound]
    compute_autocorrelation_timescales(spike_times_stim, df.loc[idx, 'cluster_id']+'-black_background')

    # Black on white background
    # ~~~~~~~~~~~~~~~~~~~~~~~~~
    et = event_times[dataset]
    et = et[0][(et[1]>=300) & (et[1]<=800)] # Filter black dots on white background

    spike_times = df.loc[idx, 'spike_times']

    time_range = (et.min(), et.max())
    lower_bound = np.where(spike_times >= time_range[0])[0][0]
    upper_bound = np.where(spike_times <= time_range[1])[0][-1]

    spike_times_stim = df.loc[idx, 'spike_times'][lower_bound:upper_bound]
    compute_autocorrelation_timescales(spike_times_stim, df.loc[idx, 'cluster_id']+'-white_background')




if __name__ == '__main__':
    main()