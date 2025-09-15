import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import processing_utils as pu



def plot_activity_to_onset(df,
                           query,
                           ax,
                           event_code,
                           event_times_all,
                           dt = 0.005,
                           time_range_before_onset = .25,
                           time_range_after_onset = .5,
                           draw_spikes = True,
                           draw_densities = True,
                           color_spikes = 'r',
                           color_densities = 'b',
                           text_visible = True,
                           ):
    
    idxs = df.query(query).index.values
    spike_densities_to_onset = pu.get_spike_densities_to_onset(df=df,
                                                            query=query,
                                                            event_code=event_code,
                                                            event_times_all=event_times_all,
                                                            dt=dt,
                                                            time_range_before_onset=time_range_before_onset,
                                                            time_range_after_onset=time_range_after_onset
                                                            )
    # for idx in idxs:
    #     unit_id = df.loc[idx, 'cluster_id']
    #     dataset = df.loc[idx, 'dataset']
    #     t0 = df.loc[idx, 'spike_times'][0]  # [s]

    #     event_times = event_times_all[dataset][0][event_times_all[dataset][1] == event_code].copy()  

    #     stim_onsets = np.astype((event_times-t0)/dt, int) # [bins]
    #     # idx_ = np.where(stim_onsets>int(time_range_before_onset/dt))[0]
    #     stim_onsets = stim_onsets[stim_onsets>int(time_range_before_onset/dt)]
    #     if len(stim_onsets) == 0:
    #         continue
        
    #     spike_densities_to_onset_idx = np.array([df.loc[idx, 'spike_density'][stim_onset-int(time_range_before_onset/dt) : stim_onset+int(time_range_after_onset/dt)] for stim_onset in stim_onsets]).T

    #     if len(spike_densities_to_onset) == 0:
    #         spike_densities_to_onset = spike_densities_to_onset_idx
    #     else:
    #         spike_densities_to_onset = np.concatenate((spike_densities_to_onset, spike_densities_to_onset_idx), axis=1)

    mean_before_onset = np.mean(spike_densities_to_onset[:int(time_range_before_onset/dt)])
    std_before_onset  = np.std(spike_densities_to_onset[:int(time_range_before_onset/dt)])

    if std_before_onset == 0:
        zscores = np.zeros_like(spike_densities_to_onset)
    else:   
        zscores = (spike_densities_to_onset - mean_before_onset) / std_before_onset

    if draw_densities:
        ax.plot(np.arange(-time_range_before_onset/dt, time_range_after_onset/dt), 
                zscores, 
                color=color_densities,
                alpha=.1
            )
    

    # Z scores
    mean_zscores = np.mean(zscores, axis=1)
    ci_lower = np.percentile(zscores, 5, axis=1)
    ci_upper = np.percentile(zscores, 95, axis=1)
    std_zscores = np.std(zscores, axis=1)


    ax.plot(np.arange(-time_range_before_onset/dt, time_range_after_onset/dt),
            mean_zscores,
            color='k',
            label='Mean z score'
            )
    ax.fill_between(np.arange(-time_range_before_onset/dt, time_range_after_onset/dt),
                    ci_lower,
                    ci_upper,
                    color='k',
                    alpha=0.2,
                    label='95% CI'
                    )
    
    # ax.plot(np.arange(-time_range_before_onset/dt, time_range_after_onset/dt),
    #         mean_zscores+std_zscores,
    #         color='k',
    #         linestyle='--',
    #         alpha=0.5,
    #         label='Mean z score + std'
    #         )
    # ax.plot(np.arange(-time_range_before_onset/dt, time_range_after_onset/dt),
    #         mean_zscores-std_zscores,
    #         color='k',
    #         linestyle='--',
    #         alpha=0.5,
    #         label='Mean z score - std'
    #         )
    
    # ax.fill_between(np.arange(-time_range_before_onset/dt, time_range_after_onset/dt),
    #             mean_zscores+std_zscores,
    #             mean_zscores-std_zscores,
    #             color='k',
    #             alpha=0.2,
    #             label='95% CI'
    #             )

    # Plot spikes
    no_spikes = 0
    ax_twin = ax.twinx()
    if draw_spikes:
        for idx in idxs:
            dataset = df.loc[idx, 'dataset']
            event_times = event_times_all[dataset][0][event_times_all[dataset][1] == event_code].copy()
            for i, stim_onset in enumerate(event_times):
                # stim_onset *= dt  # [s]
                try:
                    spike_times = np.asarray(df.loc[idx, 'spike_times']) - stim_onset
                    lower_bound = np.where(spike_times >= -time_range_before_onset)[0][0]
                    upper_bound = np.where(spike_times <= time_range_after_onset)[0][-1]
                    # spike_times = (spike_times - spike_times[0]) / dt  # Normalize to start at 0 and convert to dt units
                    spike_times_to_plot = spike_times[lower_bound:upper_bound+1]/dt
                    no_spikes += len(spike_times_to_plot)
                    ax_twin.scatter(spike_times_to_plot,
                                    np.ones_like(spike_times_to_plot)*i,
                                    marker='|',
                                    color=color_spikes,
                                    alpha=.8,
                                    )
                    # ax_twin.set_yticks([])
                except Exception as e:
                    print(f"Error plotting spikes for unit {df.loc[idx, 'cluster_id']} at stimulus onset {stim_onset}: {e}")
                    continue
            

    if draw_spikes:
        ax_twin.set_ylim(-1,21)
        ax_twin.set_ylabel('')
        ax_twin.tick_params(axis='y', colors='red')
        ax_twin.set_ylabel('Spike times per trial', color='r')
        ax.set_zorder(ax_twin.get_zorder()+1) # put ax in front of ax2
        ax.patch.set_visible(False) # hide the 'canvas'
    else:
        ax_twin.set_yticks([])
        ax_twin.set_ylabel('')

    ax.set_xlim(-time_range_before_onset/dt, time_range_after_onset/dt)
    ax.set_xticks(plt.gca().get_xticks(),
            np.astype(plt.gca().get_xticks()*dt*1000, np.int32)
            )


    ax.axvline(0, color='k', linestyle='--', label='Stimulus Onset')    
    ax.grid()
    ax.set_xlabel('Time to onset (ms)')
    ax.set_ylabel('Z scored spike density')
    

    if text_visible:
        ax.text(0.05, 0.95, f'{query}', transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'), 
                #zorder=np.inf
                )
        
 
    return ax, ax_twin

