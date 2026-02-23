import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yadg
import os 
from pathlib import Path
import glob
import xarray as xr
import re
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset, zoomed_inset_axes
from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import MaxNLocator,AutoMinorLocator
from scipy.interpolate import interp1d
import fnmatch
import json
from sklearn.metrics.pairwise import cosine_similarity
from matplotlib.patches import Patch


def update_strip_plat_json(n_technique="6",data_path= r"G:\Limit\VMP3A data\Olivier Pittet\Stripping-plating", output_file = r"G:\Limit\Olivier_Pittet\python_analysis\data\strip_platting.json"):
    print(os.listdir(data_path))
    folders = [f for f in os.listdir(data_path)]


    full_path_all_files=[]
    data_dict={}
    print(folders)
    for folder in folders[7:]:
        file=[f for f in os.listdir(f"{data_path}\\{folder}") if any(fnmatch.fnmatch(f, pattern) for pattern in [f"*{n_technique}_GCPL*.mpr"]) ]
        
        print(file)
        if file == []: continue
        elif "026" in file[0]: 
            data_dict[f"cell_number 026"]={"time_in_H":[0],"voltage":[0]}
            print("026")
        elif "028" in file[0] :
            data_dict[f"cell_number 028"]={"time_in_H":[0],"voltage":[0]}
            print("028")
        elif "052" in file[0]:
            data_dict[f"cell_number 052"]={"time_in_H":[0],"voltage":[0]}
        try :
            if "042" in file[0]:
                full_path_all_files.append(f"{data_path}/{folder}/{file[0]}")

                tree = yadg.extractors.extract(filetype="eclab.mpr", path=f"{data_path}/{folder}/{file[0]}")
            else:
                full_path_all_files.append(f"{data_path}/{folder}/{file[-1]}")

                tree= yadg.extractors.extract(filetype="eclab.mpr", path=f"{data_path}/{folder}/{file[-1]}")
            time_in_H =  [(time - tree["time"].values[0])/60**2 for time in tree["time"].values] 
            voltage= tree["Ewe"].values
            voltage = voltage.tolist()     # convert to Python list
            match = re.search(r'piol(\d{3})', folder)

            cell_number=match.group(1)
            print(cell_number)
            # Create a dictionary to store in JSON
            
            data_dict[f"cell_number {cell_number}"]={"time_in_H":time_in_H,"voltage":voltage}

        except: pass  

        # Save to JSON file
    print(os.getcwd())
    with open(output_file, "w") as f:
        json.dump(data_dict, f, indent=4)

    print(f"Data saved to {output_file}")



def plot_1_cell(cell_idx,jsonfile = r"G:\Limit\Olivier_Pittet\python_analysis\data\tech_6\strip_plating.json",inset=True,determine_failure=False,fail_line=False):
    insets=[]
    with open(jsonfile, "r") as f:
        dic =json.load(f)
    key = f"cell_number {cell_idx}"
    time_in_H = dic[key]["time_in_H"]
    voltage = dic[key]["voltage"]
    time_in_H=np.array(time_in_H)
    voltage=np.array(voltage)    
    fig,ax=plt.subplots(figsize=(20,6))
    ax.plot(time_in_H,voltage,label=cell_idx)
    plt.hlines(0,xmin=0,xmax=max(time_in_H),color="gray",ls="--",alpha=0.4)


    ax.legend(fontsize=16)    
    ax.set_xlabel("Time [H]",fontsize=16)
    ax.set_ylabel("Voltage [V]",fontsize=16)
        # Set tick label size
    ax.tick_params(axis='both', labelsize=15)

    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))  # X axis
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))  # Y axis

 # Find all switch indices where voltage changes sign
    sign_changes = np.where(np.diff(np.sign(voltage)) != 0)[0] + 1

    # Add start and end boundaries
    boundaries = np.concatenate(([0], sign_changes, [len(voltage)]))
    print(f"Detected {len(boundaries) - 1} half-cycles (strip/plating steps).")

    # Loop through each segment (strip/plating step)
    if determine_failure ==True:
        all_segment_voltage=[]
        for i in range(1,len(boundaries) - 2):
            start, end = boundaries[i], boundaries[i + 1]
            segment_time = time_in_H[start+1:end] - time_in_H[start]
            segment_voltage = np.abs(voltage[start+1:end])

            # Normalize time to [0, 1]
            normalized_time = (segment_time - segment_time[0])/(segment_time[-1] - segment_time)

            # Interpolate to uniform length
            f = interp1d(normalized_time, segment_voltage, kind="linear", fill_value="extrapolate")
            n_points=500
            resampled_voltage = f(np.linspace(0, 1, n_points))
            #print(i)
            if segment_failed(resampled_voltage,all_segment_voltage)==True: 
                fail_line=i
                print(f"failure occured at {i} hours")

    if fail_line!= False:
        ax.vlines(fail_line-1,min(voltage),max(voltage),colors="red")
      #  ax.xaxis.set_major_locator(fail_line)
    if inset==True:
        #plt.suptitle(cell_idx)
        x_inplot_range = [[2,10],[time_in_H[len(time_in_H)//2], time_in_H[len(time_in_H)//2]+8],[time_in_H[int(len(time_in_H)-len(time_in_H)*0.1)], time_in_H[int(len(time_in_H)-len(time_in_H)*0.1)]+8]]

        bbox_x_list=[-0.05,0.4,0.7]
        for x_range,bbox in zip(x_inplot_range,bbox_x_list):
            axins = inset_axes(ax, width="40%", height="100%", bbox_to_anchor=(bbox, -0.5, 0.6, 0.3), bbox_transform=ax.transAxes, loc='lower left')
            axins.plot(time_in_H, voltage, color='tab:blue')
            # Define the region to zoom in on
            x1, x2 = x_range[0],x_range[1]  # limits for x-axis of zoomed area
            axins.set_xlim(x1, x2)

            mask = (time_in_H >= x1) & (time_in_H <= x2)
            y_min, y_max = voltage[mask].min(), voltage[mask].max()
            axins.set_ylim(y_min, y_max)

            # Hide tick labels on inset
            axins.tick_params(labelleft=True, labelbottom=False)

            # Draw lines showing which region is zoomed
            mark_inset(ax, axins, loc1=3, loc2=4, fc="none", ec="0.1",alpha=0.1)
            insets.append((axins, x1, x2))
    plt.show()

def get_V_hysteresis(ref_segments):

    pos_ref_segments = [ref_segments[j] for j in range(len(ref_segments)) if j % 2 == 1 and j!=1]
    neg_ref_segments = [ref_segments[j] for j in range(len(ref_segments)) if j % 2 == 0 and j!=0]
    pos_ref_segments=pos_ref_segments[:len(neg_ref_segments)]
    neg_ref_segments=neg_ref_segments[:len(pos_ref_segments)]
    hyst_arr= np.empty_like(neg_ref_segments)

    for i,(pos_seg, neg_seg) in enumerate(zip(pos_ref_segments,neg_ref_segments)):

        ref_top5_mean = np.mean(np.sort(pos_seg)[-5:])
        ref_bottom5_mean = np.mean(np.sort(neg_seg)[-5:])
        hyst_arr[i] = ref_top5_mean+ref_bottom5_mean
    return hyst_arr

def segment_failed(seg, ref_segments, threshold=0.7, frac_limit=0.4,flat_thresh=0.4,volt_drop_thresh=0.65,flat_voltage_drop=0.85):
    """Compare a new segment to the mean of previous segments."""
    if len(ref_segments) <10:
        return False  # no reference yet → cannot fail
    len(ref_segments)
    if     len(ref_segments) % 2 == 1:  # even index → positive segment
        pos_ref_segments = [ref_segments[j] for j in range(len(ref_segments)) if j % 2 == 1 and j!=1]
        ref_mean = np.mean(pos_ref_segments, axis=0)
    else:  # odd index → negative segment
        neg_ref_segments = [ref_segments[j] for j in range(len(ref_segments)) if j % 2 == 0 and j!=0]
        ref_mean = np.mean(neg_ref_segments, axis=0)
    min_len = min(len(seg), len(ref_mean))
    v_new, v_ref = np.array(seg[:min_len]), np.array(ref_mean[:min_len])
    top5_mean = np.mean(np.sort(v_new)[-5:])   # mean of 5 highest values
    bottom5_mean = np.mean(np.sort(v_new)[:5]) # mean of 5 lowest values
    ref_top5_mean = np.mean(np.sort(v_ref)[-5:])
    ref_bottom5_mean = np.mean(np.sort(v_ref)[:5])

    diff = np.abs(v_new - v_ref) / np.maximum(v_ref, v_new)
    diff[np.isnan(diff)] = 0
    
    frac_exceeding = np.mean(diff > threshold)
    low_voltage = np.mean(v_new)<volt_drop_thresh*np.mean(v_ref[10:])
    flat_voltage_drop= np.mean(v_new)<flat_voltage_drop*np.mean(v_ref[10:])
    flatness = (top5_mean - bottom5_mean) < flat_thresh * (ref_top5_mean - ref_bottom5_mean)

    
    #print(flatness)
    if flatness ==True and flat_voltage_drop==True:
        print("failure met by flatness+ Voltage drop")
        return True
    if low_voltage == True and len(ref_segments)>20:
        print("failure met by voltage drop")
        return(True)
    #print(frac_exceeding)
    if frac_exceeding > frac_limit == True:
        print("failure met by abrupt change")
        return True
    
    #test flatness of curve 

def plot_stripping_plating_cycles(dic,key,get_specs=False,failure_cycle_removal=5):
    # Extract arrays
    cycle_fail=None
    failure_cycle_removal
    time = np.array(dic[key]["time_in_H"])
    voltage = np.array(dic[key]["voltage"])

    # Find all switch indices where voltage changes sign
    sign_changes = np.where(np.diff(np.sign(voltage)) != 0)[0] + 1

    # Add start and end boundaries
    boundaries = np.concatenate(([0], sign_changes, [len(voltage)]))
    print(f"Detected {len(boundaries) - 1} half-cycles (strip/plating steps).")

    # Loop through each segment (strip/plating step)
    colour=["red","blue"]
    all_segment_time=[]
    all_segment_voltage=[]
    early_segments_max= 10
    early_segments_voltage=np.zeros((early_segments_max,500))
    min_len_segment=None
    max_len_segment=None
    for i in range(1,len(boundaries) - 2):
        start, end = boundaries[i], boundaries[i + 1]
        segment_time = time[start+1:end] - time[start]
        segment_voltage = np.abs(voltage[start+1:end])

        # Normalize time to [0, 1]
        normalized_time = (segment_time - segment_time[0])/(segment_time[-1] - segment_time)

        # Interpolate to uniform length
        f = interp1d(normalized_time, segment_voltage, kind="linear", fill_value="extrapolate")
        n_points=500
        resampled_voltage = f(np.linspace(0, 1, n_points))
        #print(i)
        if segment_failed(resampled_voltage,all_segment_voltage)==True and len(all_segment_voltage)!=0: 
            plot_1_cell(re.sub(r'\D', '', str(key)),fail_line=i)
            print(f"{key} has failed at cycle {i}")
            cycle_fail=[i,True]
            all_segment_voltage=all_segment_voltage[:-failure_cycle_removal]
            break
        
        all_segment_voltage.append(resampled_voltage)
        if i <=early_segments_max-1 :
            early_segments_voltage[i]=resampled_voltage
    print("done adding cycles to analyse")
    # Separate positive and negative steps
    print(len(all_segment_voltage))

    V_hysteresis=np.median(get_V_hysteresis(all_segment_voltage))
    
    #fig, ax= plt.subplots()

    for counter,(segment_array,label) in enumerate(zip([all_segment_voltage,early_segments_voltage],["until failure",f"first {early_segments_max}"])):
        positive_voltage = np.array([seg for l, seg in enumerate(segment_array) if l % 2 == 1])
        negative_voltage = np.array([seg for l, seg in enumerate(segment_array) if l % 2 == 0])

        # Compute mean across each group
        mean_positive_curve = np.mean(positive_voltage, axis=0)
        mean_negative_curve = np.mean(negative_voltage, axis=0)
        #print(mean_negative_curve)
        skip_first_idx=5
        #try:
        #assert len(np.linspace(0,1,len(mean_positive_curve[skip_first_idx:]))) ==  len(mean_negative_curve[skip_first_idx:]), "length issues"
                    
        #ax.plot(np.linspace(0,1,len(mean_positive_curve[skip_first_idx:])), mean_positive_curve[skip_first_idx:], label=f"pos {label}")
        #ax.plot(np.linspace(0,1,len(mean_negative_curve[skip_first_idx:])), mean_negative_curve[skip_first_idx:], label=f"neg {label}")
        ##print(mean_negative_curve[skip_first_idx:])
        ##print(rmse(mean_negative_curve[skip_first_idx:],mean_positive_curve[skip_first_idx:]))
        #ax.xaxis.set_major_locator(MaxNLocator(nbins=4))   # 4 major ticks
        #ax.xaxis.set_minor_locator(AutoMinorLocator(2))    # 1 minor between majors

        #ax.yaxis.set_major_locator(MaxNLocator(nbins=3))   # 3 major ticks
        #ax.yaxis.set_minor_locator(AutoMinorLocator(2))    # 1 minor between majors
        #ax.legend(fontsize=16)    
        #ax.tick_params(axis='both', labelsize=15)
        try:    
            if counter==0:
                cos_sim=cosine_similarity(mean_negative_curve[skip_first_idx:].reshape(1,-1),mean_positive_curve[skip_first_idx:].reshape(1,-1))
                print(key,cos_sim)
            else:
                cos_sim_early=cosine_similarity(mean_negative_curve[skip_first_idx:].reshape(1,-1),mean_positive_curve[skip_first_idx:].reshape(1,-1)) 
                print(key,cos_sim_early)
        except: 
            cos_sim=0
            cos_sim_early=0
            print("mean curves not calculable")
        #ax.set_xlabel("Time [h]",fontsize="16")
        #ax.set_ylabel("|Voltage| [V]",fontsize="16")
        #ax.legend(fontsize=16)
        #fig.suptitle(key) 
    #plt.tight_layout()
   
    #plt.show()
#except: 
    # print("plotting failed")
    # pass
    #plt.text(0.5,0.5,s=rmse(mean_negative_curve[skip_first_idx:min_len_curve],mean_positive_curve[skip_first_idx:min_len_curve]))
    #print(rmse_func(mean_negative_curve[skip_first_idx:],mean_positive_curve[skip_first_idx:]))
    #print(len(mean_negative_curve[skip_first_idx:]),len(mean_positive_curve[skip_first_idx:]))
    #cos_sim=cosine_similarity(mean_negative_curve[skip_first_idx:],mean_positive_curve[skip_first_idx:])

    if cycle_fail==None: 
        cycle_fail=[len(boundaries-1),False]
        plot_1_cell(re.sub(r'\D', '', str(key)))
    if get_specs==True:
        specs_dic= get_cell_specs(key)
        return cos_sim,cycle_fail,cos_sim_early,specs_dic,V_hysteresis

    return cos_sim,cycle_fail,cos_sim_early,V_hysteresis

def get_cell_specs(cell_idx, data_path=r"G:\Limit\VMP3A data\Olivier Pittet\Stripping-plating"):
    # List all folders
    folders = os.listdir(data_path)
    cell_idx= re.sub(r"\D","",cell_idx)
    
    # Find folder that contains the cell index
    folder_matches = [f for f in folders if cell_idx in f]
    if not folder_matches:
        raise FileNotFoundError(f"No folder found containing '{cell_idx}'")
    folder = folder_matches[0]
    
    # Find file matching pattern (you can add more patterns if needed)
    file_matches = [
        f for f in os.listdir(os.path.join(data_path, folder))
        if fnmatch.fnmatch(f, f"*piol{cell_idx}*.mps")
    ]
    if not file_matches:
        raise FileNotFoundError(f"No matching .mps file found in {folder}")
    file = file_matches[0]
    print(file)

    file_path = os.path.join(data_path, folder, file)

    # Read the file
    with open(file_path, "r") as f:
        content = f.read()

    # ✅ print first few lines for check
    #print("\n".join(content.splitlines()[:10]))  # first 10 lines
    #print(content.splitlines())
    electrolyte= [[re.sub("Electrolyte : ","", string=f) for f in content.splitlines() if "Electrolyte :"in f][0],[re.sub("Comments : ","", string=f) for f in content.splitlines() if " electrolyte"in f][0] ]
    print(electrolyte)
    spacers = [re.sub("Comments : ","", string=f) for f in content.splitlines() if "Comments : SS spacer"in f ][0]
    print(spacers)
    electrode_material= [[re.sub("Comments : ","", string=f) for f in content.splitlines() if "Comments : Zn"in f],[re.sub("Comments : ","", string=f) for f in content.splitlines() if "Comments"in f][0] ] 
    print(electrode_material)
    separator= [re.sub("Comments : ","", string=f) for f in content.splitlines() if "Comments : Whatman"in f ][0]
    print(separator)
    disposition = [re.sub("Comments : ","", string=f) for f in content.splitlines() if "Comments : bottom case"in f ][0]
    print(disposition)
    print(file)
    match = re.search(r"stripping-plating\s+([\d.]+)",file)
    if match:
        current_density = match.group(1)
    else: current_density = 2
    print(current_density)    
    match = re.search(r"-2\s+([\d.]+)",file)
    if match:
        hours_per_half_cycle = match.group(1)
    else: hours_per_half_cycle = 1
    print(hours_per_half_cycle)
    specs_dic = {
        "cell_name": f"cell_number {cell_idx}",
        "electrolyte": electrolyte,
        "spacers": spacers,
        "electrode material": electrode_material,
        "separator": separator,
        "disposition": disposition,
        "current_density": current_density,
        "hours_per_half_cycle": hours_per_half_cycle 
    }
    return specs_dic

def clean_PEIS(real_axis,neg_imag_axis):

    neg_imag_axis = np.array(neg_imag_axis)
    real_axis= np.array(real_axis)

    # Compute forward and backward differences
    diff_prev = np.abs(neg_imag_axis[1:-1] - neg_imag_axis[:-2])
    diff_next = np.abs(neg_imag_axis[1:-1] - neg_imag_axis[2:])

    # A point is an outlier if it's far from both neighbors
    threshold_factor = 20  # tweak this based on data
    mask = ((diff_prev < threshold_factor * diff_next) & (diff_next < threshold_factor * diff_prev))
    mask &= (neg_imag_axis[1:-1] >= 0)

    #mask = [True]+mask+[True]
    print(mask)
    # Keep only good points
    print(len(mask),len(real_axis[1:-1]))
    real_axis= real_axis[1:-1]
    neg_imag_axis= neg_imag_axis[1:-1]
    filtered_x,filtered_y = real_axis[mask],neg_imag_axis[mask]
    return filtered_x,filtered_y
            


def format_seconds_to_hhmmss(seconds):
    "changes seconds to hhmmss format"
    hours = seconds // (60*60)
    seconds %= (60*60)
    minutes = seconds // 60
    seconds %= 60
    return "%02ih%02imin%02is" % (hours, minutes, seconds)
def get_AM_mass(MPL_file): #can open any MPL file
    "reads the mass of a run, will get the first MPL it finds" 
    
    # Read the file
    with open(MPL_file, "r") as f:
        content = f.read()
    AM_mass= [re.sub("Characteristic mass : ","", string=f) for f in content.splitlines() if "Characteristic mass" in f][0]
    
    if AM_mass[-2:]=="mg":
        AM_mass=float(AM_mass[:-2])*10**(-3) #conversion from [mg] to [g]
    else: 
        print("check the units of the active mass") 
    return AM_mass

def get_len_rates(MPR_name,MPL_folder,path):
    "gives how many loops have been done for each c-rate"
    MPL_files = [str(p) for p in path.glob(f"{MPL_folder}/*.mp[ls]")] #MPL and MPS files contain the same informations    
    #print("MPL_files: \n",MPL_files)

    MPL_file = [f for f in MPL_files if MPR_name in f][0]
    print(MPL_file)

    with open(MPL_file, "r") as f:
        content = f.read()
        #print(content)
        Nc_cycles = [f[10:] for f in content.splitlines() if "nc cycles" in f][-1] # grabs from the last GCPL technique 
        Nc_cycles= [float(x) for x in Nc_cycles.split()]
        Nc_cycles = [x+1 for x in Nc_cycles if x !=0] #keep only the values of loops, +1 to account for first cycle       
        print(Nc_cycles)  
    return Nc_cycles

path= Path(r"G:\Limit\VMP3A data\Olivier Pittet\Stripping-plating") # set the path to the data folders
#print(path)
folders = [
    f for f in os.listdir(path)
    if os.path.isdir(os.path.join(path, f))
    ]
# if data folders are to be ignored in the master folder 
#faulty_folders= [r"G:\Limit\VSP LA174\Edouard\0_Validation\LYBC_SGR_2506_01\Full cell\C_250917_01_40_60_3mAhcm2",r"G:\Limit\VSP LA174\Edouard\0_Validation\LYBC_SGR_2506_01\Full cell\C_250917_02_2mAhcm2_InLi"]
#for f in folders:
    #if f in faulty_folders:
        #print(f"{f} has been removed")
        #folders.remove(f)

#folders= folders[97:-2] #folders with full cells data  
#for folder in folders:
    #print("------------------------------")
    #print(folder)
    #for mpr_data in Path(f"{path}/{folder}").glob("*.mpr"):
        #filename = Path(mpr_data).name

        #print("   ",filename)
        ##print(f"mpr data file: {mpr_data.stem}")
        #repet_per_c_rate= get_len_rates(MPL_folder=folder,MPR_name=mpr_data.stem[:6],path=path)
        #print(repet_per_c_rate)


def get_CD_rates(MPR_name,MPL_folder,path):
    "reads the Charge and Discharge rates"
    MPL_files = [str(p) for p in path.glob(f"{MPL_folder}/*.mp[ls]")] #checks for both mpl and mps files

    MPL_file = [f for f in MPL_files if MPR_name in f][0]

    with open(MPL_file, "r") as f:
        content = f.read()

        try: 
            CD_rates= [f[1:] for f in content.splitlines() if "N   " in f][1]
            CD_rates= [float(x) for x in CD_rates.split()]

            C_rates=[CD_rates[i] for i in range(1,len(CD_rates)) if i%2==1]
            D_rates=[CD_rates[i] for i in range(1,len(CD_rates)) if i%2==0]

        
            return C_rates,D_rates
        except: print("not a rate test") 

    
def get_V_cutoffs(MPL_folder, MPR_name,path):
    "reads the cutoffs of an MPL file"
    MPL_files = [str(p) for p in path.glob(f"{MPL_folder}/*.mp[ls]")]
    print(MPL_files)
    MPL_file = [f for f in MPL_files if MPR_name[:7] in f][0] #the different methods are at the end and should not be part of this 
    with open(MPL_file, "r") as f:
        content = f.read()

    line= [f[6:] for f in content.splitlines() if "EM" in f][0] #skip the text and flatten the list

    cutoffs= [float(x) for x in line.split()]


    charge_cut= cutoffs[1]
    discharge_cut=cutoffs[2]

    print(f"charge cutoff={charge_cut}V, discharge cutoff={discharge_cut}V" )
    return charge_cut,discharge_cut

def load_mpr_data(mpr_path):
    "extract the data of the tree"
    datatree = yadg.extractors.extract("eclab.mpr", mpr_path)
    return {
        "time": datatree["time"].values,
        "Q": datatree["Q charge or discharge"].values,
        "HC": datatree["half cycle"].values,
        "Ewe": datatree["Ewe"].values,
    }
def extract_cycle(data, cycle):
    "applies a mask for a cycle to filter out the rest"
    hc_charge = cycle * 2
    hc_discharge = cycle * 2 + 1

    mask_ch = data["HC"] == hc_charge

    mask_dis = data["HC"] == hc_discharge

    return {
        "mask_charge": mask_ch,
        "mask_discharge": mask_dis,
        "charge": {k: v[mask_ch] for k, v in data.items()},
        "discharge": {k: v[mask_dis] for k, v in data.items()},
    }

def compute_cycle_metrics(charge, discharge, mass, time_cutoff=30):
    "computes the usual metrics based on a truncated version of the data "
    "(starts after a certain time and stops as the V threshold is reached)"
    t_ch = charge["time"] - charge["time"][0]
    t_dis = discharge["time"] - discharge["time"][0]
# idx when reaching the cutoff value
    idx_ch = np.argmax(charge["Ewe"]) 
    idx_dis = np.argmin(discharge["Ewe"])
#idx after the initialisation time, default: 30s 
    idx_30s_ch = np.searchsorted(t_ch, time_cutoff)
    idx_30s_dis = np.searchsorted(t_dis, time_cutoff)

    return {
        "idxini_ch": idx_30s_ch,
        "idxini_dis": idx_30s_dis,
        "idx_ch_cut": idx_ch,
        "idxd_cut": idx_dis,
        "Ewe_charge":charge["Ewe"],
        "Ewe_discharge": discharge["Ewe"],
        "Ewe_charge_trunc": charge["Ewe"][idx_30s_ch:idx_ch],
        "Ewe_discharge_trunc": discharge["Ewe"][idx_30s_dis:idx_dis],
        "Q_charge_norm": charge["Q"] / mass,
        "Q_discharge_norm": -discharge["Q"] / mass,
        "t_cutoff_charge": t_ch[idx_ch],
        "t_cutoff_discharge": t_dis[idx_dis],
    }
def print_cycle_data(cycle,Ewech_trunc,Ewed_trunc,Dis_energy,t_ch_cut,t_d_cut):
            print("--------------------------------------------------")
            print(f"cycle {cycle}: \n\n - Mean truncated voltages \n charge: {np.mean(Ewech_trunc):.2f}V \n discharge: {np.mean(Ewed_trunc):.2f}V")
            print(f"\n- Time to reach cutoff: \n charge: {format_seconds_to_hhmmss(t_ch_cut)} \n discharge: {format_seconds_to_hhmmss(t_d_cut)}")
            print(f"discharge energy:{Dis_energy:.2f} Wh")

def collect_cycle_data(cycle_stats,cycle, Ewech_trunc, Ewed_trunc, Dis_energy, t_ch_cut, t_d_cut):
    "collects the data for different cycles to plot (see plot_cycles_stats)"
    
    cycle_stats["cycle"].append(cycle)
    cycle_stats["V_charge"].append(np.mean(Ewech_trunc))
    cycle_stats["V_discharge"].append(np.mean(Ewed_trunc))
    cycle_stats["t_charge"].append(t_ch_cut)
    cycle_stats["t_discharge"].append(t_d_cut)
    cycle_stats["E_discharge"].append(Dis_energy)
    return cycle_stats

def plot_cycles_stats(cycle_dict,full_cycles):
    "uses the dict built by collect_cycle_data to plot the average V, time to reach the V cutoff "
    "and the discharge energy"
    x = np.arange(len(full_cycles))
    width = 0.35

    fig_bar, axs = plt.subplots(2, 2, figsize=(12, 8))

    # 1️⃣ Mean truncated voltage
    axs[0, 0].bar(x - width/2, cycle_dict["V_charge"], width,color=cycle_dict["colors"],hatch="/")
    axs[0, 0].bar(x + width/2, cycle_dict["V_discharge"], width,color=cycle_dict["colors"],hatch='\\')
    axs[0, 0].set_title("Mean voltage",fontsize="16")
    axs[0, 0].set_ylabel("Voltage [V]",fontsize="14")
    axs[0, 0].set_xticks(x)
    bot_lim=np.min(cycle_dict["V_discharge"])*0.9
    top_lim=np.max(cycle_dict["V_charge"])*1.1
    axs[0, 0].tick_params(axis='both', which='major', labelsize=10)
    axs[0, 0].set_ylim(bottom=bot_lim,top=top_lim)
    axs[0, 0].set_xticklabels(full_cycles,fontsize="14")
    axs[0, 0].tick_params(axis='x', labelrotation=45)
    axs[0, 0].tick_params(axis='both', which='major', labelsize=14)
    axs[0, 0].legend()

    # 2️⃣ Time to cutoff
    axs[0, 1].bar(x - width/2, np.array(cycle_dict["t_charge"])/3600, width,color=cycle_dict["colors"],hatch="/")
    axs[0, 1].bar(x + width/2, np.array(cycle_dict["t_discharge"])/3600, width,color=cycle_dict["colors"],hatch="\\")
    axs[0, 1].set_title("Time to cutoff",fontsize="16")
    axs[0, 1].set_ylabel("Time [h]",fontsize="14")
    axs[0, 1].set_xticks(x)
    axs[0, 1].tick_params(axis='x', labelrotation=45)
    axs[0, 1].set_xticklabels(full_cycles,fontsize="14")
    axs[0, 1].tick_params(axis='both', which='major', labelsize=14)
    axs[0, 1].legend()

    # 3️⃣ Discharge energy
    axs[1, 0].bar(x, cycle_dict["E_discharge"],color=cycle_dict["colors"])
    axs[1, 0].set_title("Discharge energy",fontsize="16")
    axs[1, 0].set_ylabel("Energy [Wh]",fontsize="14")
    axs[1, 0].set_xlabel("Cycles",fontsize="14")
    axs[1, 0].set_xticks(x)
    axs[1, 0].tick_params(axis='x', labelrotation=45)

    axs[1, 0].tick_params(axis='both', which='major', labelsize=14)
    axs[1, 0].set_xticklabels(full_cycles,fontsize="14")

    # 4️⃣ Empty / optional extra metric
    axs[1, 1].axis("off")  # or use for another stat later

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    legend_handles = [
        Patch(facecolor="white", edgecolor="black", hatch="///", label="Charge"),
        Patch(facecolor="white", edgecolor="black", hatch="\\\\\\", label="Discharge"),
    ]
    
    for ax in axs[0]:

        ax.legend(
            handles=legend_handles,
            loc="upper right",
            frameon=False,
            fontsize="14"
        )

def concat_dicts(dicts):
    "takes dicts with the same keys and build one with the all the data"
    return {
        k: np.concatenate([d[k] for d in dicts])
        for k in dicts[0]
    }

def aggregate_GCPLs(path,mpr_folder):
    "grabs all the GCPL files from a folder and concatenates them"
    tree_list= []
    HC_list= []
    for mpr_data in Path(f"{path}/{mpr_folder}").glob("*.mpr"):
        print(mpr_data)
        
        name = mpr_data.stem
        if "GCPL" in name: 
            treedata= load_mpr_data(mpr_data)
            HC= treedata["HC"]
            try:
                HC+= HC_list[-1][-1]+1 #increment all HC entries by the last cycle of the last file 

            except: pass
            HC_list.append(HC)
            tree_list.append(treedata)

    charge_cutoff,discharge_cutoff = get_V_cutoffs(mpr_folder,name[:6],path)  
    agg_dicts = concat_dicts(tree_list)
    agg_dicts["HC"]=np.concatenate(HC_list)
    return charge_cutoff,discharge_cutoff,concat_dicts(tree_list)