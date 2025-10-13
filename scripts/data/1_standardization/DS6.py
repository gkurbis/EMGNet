# %% [markdown]
# ## Imports

# Import all necessary libraries
import os
import gc
import warnings
import pandas as pd
import numpy as np
import h5py
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy import signal

warnings.simplefilter(action='ignore', category=FutureWarning)
gc.collect()

# --- DATASET LOCATION SETUP ---
# Use project-relative paths only
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
dataset_location = os.path.join(project_root, 'data')
print(f"Using dataset location: {dataset_location}")
# ## Standardize Dataset 

# %%

# Define directories (project-relative)
dataset_input_path = os.path.join(dataset_location, "1_raw", "DS6_Schulte", "HDF5")
standardized_output_path = os.path.join(dataset_location, "2_standardized", "DS6_Schulte")

# Create the standardized data directory if it does not exist
os.makedirs(standardized_output_path, exist_ok=True)

# Update the mode values
mode_mapping = {
    -2: 'between_recordings',
    -1: 'data_error',
    0: 'outside_of_scope',
    1: 'standing',
    2: 'level_ground_walking',
    2.1: 'outside_of_scope',
    3: 'stairs_ascent',
    4: 'stair_descent',
    5: 'ramp_ascent',
    6: 'ramp_descent',
    7: 'level_ground_walking',
    7.1: 'level_ground_walking',
    7.2: 'level_ground_walking',
    7.3: 'level_ground_walking',
    8.1: 'outside_of_scope',
    8.2: 'outside_of_scope',
    8.3: 'outside_of_scope',
    8.4: 'outside_of_scope',
    8.5: 'outside_of_scope',
    8.6: 'outside_of_scope',
    8.7: 'outside_of_scope',
    8.8: 'outside_of_scope',
    9: 'laying_down',
}

# Loop through each subject .hdf5 file with a progress bar
# Only select MP1 and MP3 data files sence these are only bipolar EMG data trials
for subj in tqdm([f for f in os.listdir(dataset_input_path) if f.endswith('.hdf5') and (f.startswith('MP1') or f.startswith('MP3'))], desc="Processing .hdf5 files"):
    hf = h5py.File(os.path.join(dataset_input_path, subj))

    # Initialize a list to store DataFrames for each trial
    trial_dfs = []

    # Loop through each day in the file
    for day in hf:
        if 'Day' not in day:
            continue

        # Loop through each trial in the day
        for trial in hf[day]:
            if 'Trial' not in trial:
                continue

            # Load the trial data
            trial_data = hf[day][trial]

            # Initialize emg_data dictionary
            emg_data = {}

            # Loop through each side separately
            for side in ['Left', 'Right']:
                for muscle in ['BF', 'RF', 'TA', 'GM']:
                    emg_key = f'EMG_{side}_{muscle}'
                    if emg_key not in trial_data:
                        continue
                    uniform_key = f'EMG_{muscle}'
                    emg_data[uniform_key] = trial_data[emg_key][()].flatten()

                # Load the mode data
                mode = trial_data['Label'][()].flatten()

                # For MP3 data, downsample the data to 1000Hz if necessary
                if subj.startswith('MP3'):
                    downsample_factor = int(2000 / 1000)
                    for muscle in ['BF', 'GM', 'RF', 'TA']:
                        uniform_key = f'EMG_{muscle}'
                        # Downsample EMG data using a FIR filter
                        emg_data[uniform_key] = signal.decimate(emg_data[uniform_key], downsample_factor, ftype='fir')
                    mode_length_before_downsample = len(mode)
                    mode = mode[::downsample_factor]  # Downsample mode without filtering

                # Create the time array based on the downsampled EMG data length
                reference_length = len(next(iter(emg_data.values())))  # Get length from any EMG array
                # create a time array with 1ms intervals with length equal to the mode length
                time = np.arange(0, reference_length) / 1000

                # Ensure all arrays are aligned to the same length
                end_of_recording = np.zeros(reference_length)
                end_of_recording[-1] = 1
                subj_id = subj.replace('.hdf5', '')

                # Create a dictionary for DataFrame initialization
                data_dict = {
                    'Time Stamp(s)': time,
                    'Mode': mode,
                    'End_of_Recording': end_of_recording,
                    'Side': [side] * reference_length
                }

                # Add EMG data to the dictionary
                for emg_key, emg_value in emg_data.items():
                    data_dict[emg_key] = emg_value

                # Create and append the DataFrame
                try:
                    df = pd.DataFrame(data_dict)
                    trial_dfs.append(df)
                except ValueError as e:
                    print(f"Error creating DataFrame for {subj} {day} {trial} {side}: {e}")
                    print("Array lengths in data_dict causing the error:")
                    for key, value in data_dict.items():
                        print(f"{key}: {len(value)}")
                    continue

    # Combine all trial DataFrames into one DataFrame for the subject
    if trial_dfs:
        df_all = pd.concat(trial_dfs, ignore_index=True)

        # Optional mapping for mode
        df_all['Mode'] = df_all['Mode'].map(mode_mapping)

        # Save the DataFrame to a CSV file
        output_csv_file = os.path.join(standardized_output_path, f'DS6_{subj_id}.csv')
        df_all.to_csv(output_csv_file, index=False)

# %% [markdown]
# ## Preprocess Data 

# %% [markdown]
# ### 1. Resample Data to 1000Hz
# - **Objective:** Resample to the standardized Sampling rate of 1000Hz
# - **Procedure:**
#   - This was completed during the initial standardization process for data efficiency
# 
# ### 2. Band-Pass Filter EMG Data
# - **Objective:** Remove noise and artifacts outside the primarly frequency range of 20-500Hz range.
# - **Procedure:**
#   - Ideal 20-500Hz (Akhami)
#   - Low limit dataset - DS_1 Gregg - 40Hz
#   - Upper limit dataset - DS_3 Carmargo - 400Hz
#   - Therefor lets sample in the range 40Hz - 400Hz
# 
# ### 3. Notch Filter EMG Data
# - **Objective:** Remove noise from AC current 
# - **Procedure:**
#   - Notch filter at 60Hz for North American Standard
#   - Notch filter at 50Hz for European Standard
# 
# ### 4. Fully Rectify EMG Data
# - **Objective:** Convert all EMG signal values to positive by taking the absolute value.
# - **Procedure:** Identify EMG columns and apply absolute value transformation.
# 
# ### 5. Normalize EMG Data
# - **Objective:** Scale the EMG signals to standardize the amplitude for each individual
# - **Procedure:** Using a Task based MDM - Mean Dynamic Method - Approach
#   - Isolate data for level_ground walking tasks
#   - Calculate the mean value for level_ground_walking for each patient
#   - Normalize each patients data to be a percentage of the users mean value for level_ground_walking
# 

# %%

# Define directories (project-relative)
standardized_input_path = os.path.join(dataset_location, "2_standardized", "DS6_Schulte")
processed_output_path = os.path.join(dataset_location, "3_preprocessed", "DS6_Schulte")
os.makedirs(processed_output_path, exist_ok=True)

# Walk through each file in the directory
for root, _, files in os.walk(standardized_input_path):
    # Initialize tqdm progress bar for each file
    for file in tqdm(files, desc="Processing files"):
        if file.endswith('.csv'):
            # Load the raw data file to df 
            file_path = os.path.join(root, file)
            df = pd.read_csv(file_path)

            # print(f"Processing file: {file_path}")

            # Check for NaNs after loading the CSV
            if df.isnull().values.any():
                df.fillna(method='ffill', inplace=True)
                print(f"NaN values present after loading CSV for file, replaced with nearest value: {file_path}")

            # Rename GM to MG
            df.rename(columns={'EMG_GM': 'EMG_MG'}, inplace=True)

            emg_columns = [col for col in df.columns if 'EMG' in col]

            # Filter data 40-400 Hz bandpass filter for EMG data
            bandpass_filter = signal.butter(10, [40, 400], 'bandpass', fs=1000, output='sos')
            notch_filter = signal.butter(10, [59, 61], 'bandstop', fs=1000, output='sos')
            
            for col in emg_columns:
                df[col] = signal.sosfilt(bandpass_filter, df[col])
                df[col] = signal.sosfilt(notch_filter, df[col])

            # Check for NaNs after filtering
            for col in emg_columns:
                if np.isnan(df[col]).any():
                    print(f"NaN values present after filtering in column {col} for file: {file_path}")

            # Fully rectify the data
            for col in emg_columns:
                df[col] = np.abs(df[col])   

            # Normalization - mean dynamic method
            level_ground_df = df[df['Mode'].isin(['level_ground_walking', 'Level Ground'])]
            
            for col in emg_columns:
                mean_amplitude = level_ground_df[col].mean()
                df[col] = df[col] / mean_amplitude

            # Check for NaNs after normalization
            for col in emg_columns:
                if np.isnan(df[col]).any():
                    print(f"NaN values present after normalization in column {col} for file: {file_path}")

            # Save the processed data to the processed_data_folder
            relative_path = os.path.relpath(file_path, standardized_input_path)
            new_file_path = os.path.join(processed_output_path, relative_path)

            os.makedirs(os.path.dirname(new_file_path), exist_ok=True)
            df.to_csv(new_file_path, index=False)

            # print(f"Processed data saved to {new_file_path}")

# %% [markdown]
# ## Summarize Datasets Composition 

# %%
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Define file paths (project-relative)
processed_data_folder = processed_output_path

# Dataset Summary
def plot_dataset_summary(processed_data_folder):
    mode_counts = {}
    total_time = 0
    patient_counts = {}
    
    # Iterate through all processed files with a progress bar
    for root, _, files in os.walk(processed_data_folder):
        for file in tqdm(files, desc="Processing files", unit="file"):
            if file.endswith('.csv'):
                file_path = os.path.join(root, file)
                df = pd.read_csv(file_path)
                
                # Use the filename (excluding .csv) as the patient ID
                patient_id = os.path.splitext(file)[0]
                
                # Update patient data count based on the length of the data in this file
                patient_counts[patient_id] = len(df)
                
                # Update total time based on the time span of the data in this file
                total_time += len(df) / 1000
                
                # Count the occurrences of each mode
                for mode in df['Mode'].unique():
                    mode_time = df[df['Mode'] == mode]['Time Stamp(s)'].count()
                    if mode in mode_counts:
                        mode_counts[mode] += mode_time
                    else:
                        mode_counts[mode] = mode_time
    
    # Convert mode counts to DataFrame
    mode_df = pd.DataFrame(list(mode_counts.items()), columns=['Mode', 'Count'])
    mode_df['Percentage'] = (mode_df['Count'] / mode_df['Count'].sum()) * 100
    
    # Convert patient counts to DataFrame and calculate percentages
    patient_df = pd.DataFrame(list(patient_counts.items()), columns=['Patient_ID', 'Data Points'])
    patient_df['Percentage'] = (patient_df['Data Points'] / patient_df['Data Points'].sum()) * 100
    
    # Plot Mode distribution and Patient data distribution
    plt.figure(figsize=(15, 10))
    
    # Bar plot of Mode distribution
    plt.subplot(2, 2, 1)
    sns.barplot(x='Mode', y='Count', data=mode_df)
    plt.title('Distribution of Modes')
    
    # Pie chart of Mode distribution
    plt.subplot(2, 2, 2)
    plt.pie(mode_df['Percentage'], labels=mode_df['Mode'], autopct='%1.1f%%', startangle=140)
    plt.title('Percentage of Each Mode')
    
    # Pie chart for patient data distribution
    plt.subplot(2, 1, 2)
    plt.pie(patient_df['Percentage'], labels=patient_df['Patient_ID'], autopct='%1.1f%%', startangle=140)
    plt.title('Patient Data Distribution')
    
    plt.tight_layout()
    plt.show()
    
    # Print total time
    print(f'Total Time in Dataset: {total_time / 60:.2f} minutes')
    
    # Print patient data distribution
    print(f'Total number of patients: {len(patient_counts)}')
    print("Distribution of data points per patient:")
    print(patient_df)

# Plot Dataset Summary
plot_dataset_summary(processed_data_folder)

# %% [markdown]
# ## Explore Dataset info

# %%
# Load Hdf5 file from E:\U of T - Main Repo\EMG_Datasets\IEEE EMGNet V3\Data\1_Raw_Datasets\DS6_Schulte\HDF5\MP309.hdf5
hf_MP1 = h5py.File(r'E:\U of T - Main Repo\EMG_Datasets\IEEE EMGNet V3\Data\1_Raw_Datasets\DS6_Schulte\HDF5\MP101.hdf5')
hf_MP3 = h5py.File(r'E:\U of T - Main Repo\EMG_Datasets\IEEE EMGNet V3\Data\1_Raw_Datasets\DS6_Schulte\HDF5\MP301.hdf5')


# %%
# display the keys in the hdf5 file
print(hf_MP1.keys())
print(hf_MP3.keys())

# %%
# load the data from 'Day_1' key and display the keys
MP1_day_1 = hf_MP1['Day_1']
print(MP1_day_1.keys())

# do the same for MP3
MP3_day_1 = hf_MP3['Day_1']
print(MP3_day_1.keys())

# %%
# Load 'Trial_01' data from 'Day_1' and display the keys
MP1_trial_01 = MP1_day_1['Trial_01']
print(MP1_trial_01.keys())

# do the same for MP3
MP3_trial_01 = MP3_day_1['Trial_01']
print(MP3_trial_01.keys())


# %%
# load the 'EMG_Left_TA' data from 'Trial_01'
emg_left_ta = MP1_trial_01['EMG_Left_TA']
print(emg_left_ta)

emg_right_ta = MP1_trial_01['EMG_Right_TA']
print(emg_right_ta)

# Load the same for RF
emg_left_rf = MP1_trial_01['EMG_Left_RF']
print(emg_left_rf)

emg_right_rf = MP1_trial_01['EMG_Right_RF']
print(emg_right_rf)

# Load the same for BF
emg_left_bf = MP1_trial_01['EMG_Left_BF']
print(emg_left_bf)

emg_right_bf = MP1_trial_01['EMG_Right_BF']
print(emg_right_bf)

# Load the same for GM
emg_left_gm = MP1_trial_01['EMG_Left_GM']
print(emg_left_gm)

emg_right_gm = MP1_trial_01['EMG_Right_GM']
print(emg_right_gm)

# Load the same for 'Time'
time = MP1_trial_01['Time']
print(time)

# Load the same for 'Label'
label = MP1_trial_01['Label']
print(label)


# %%
# Do the same for MP3
# load the 'EMG_Left_TA' data from 'Trial_01'
emg_left_ta = MP3_trial_01['EMG_Left_TA']
print(emg_left_ta)

emg_right_ta = MP3_trial_01['EMG_Right_TA']
print(emg_right_ta)

# Load the same for RF
emg_left_rf = MP3_trial_01['EMG_Left_RF']
print(emg_left_rf)

emg_right_rf = MP3_trial_01['EMG_Right_RF']
print(emg_right_rf)

# Load the same for BF
emg_left_bf = MP3_trial_01['EMG_Left_BF']
print(emg_left_bf)

emg_right_bf = MP3_trial_01['EMG_Right_BF']
print(emg_right_bf)

# Load the same for GM
emg_left_gm = MP3_trial_01['EMG_Left_GM']
print(emg_left_gm)

emg_right_gm = MP3_trial_01['EMG_Right_GM']
print(emg_right_gm)

# Load the same for 'Time'
time = MP3_trial_01['Time']
print(time)

# Load the same for 'Label'
label = MP3_trial_01['Label']
print(label)


# %%
# print out the unique values in label and how often they occur
unique, counts = np.unique(label, return_counts=True)
print(np.asarray((unique, counts)).T)


