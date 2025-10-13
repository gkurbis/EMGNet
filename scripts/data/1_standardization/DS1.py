
# Import all necessary libraries
import os
import gc
import warnings
import pandas as pd
import numpy as np
import h5py
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from scipy import signal, interpolate

warnings.simplefilter(action='ignore', category=FutureWarning)
gc.collect()

# %%
# --- DATASET LOCATION SETUP ---
# Use project-relative paths only
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
dataset_location = os.path.join(project_root, 'data')
print(f"Using dataset location: {dataset_location}")

# %% [markdown]
# ## Standardize Dataset 

# %% [markdown]
# For each patient: 
# - Load EMG Signals for left and right [TA, MG, BF, RF]
# - Corresponding Modes Labels:
#     0=Standing
#     1=Sitting
#     2=Level Ground Walking
#     3=Stair Ascent
#     4=Stair Descent
#     5=Ramp Ascent
#     6=Ramp Descent
#     7=Jumping
# - Gait Phase (if available)
#     1 = Stance 
#     2 = Swing 
#     3 = Mid-swing
# - Events (if available)
#     1 = Right heel contact
#     2 = Right toe off
#     3 = Left heel contact
#     4 = Left toe off
# - Walking Speed (if available)
#     e.g., 1 m/s
# - *If there are multiple recordings for each patient, record the final frame for each sequence

# %%

# Define directories (project-relative)
dataset_input_path = os.path.join(dataset_location, "1_raw", "DS1_Embry")
standardized_output_path = os.path.join(dataset_location, "2_standardized", "DS1_Embry")

# Load the Matlab file (ensure the .mat file is in the correct project-relative location)
mat_data = h5py.File(os.path.join(dataset_input_path, "MatLab_Data", "InclineExperiment.mat"), "r")
subject_data = mat_data["Continuous"]

# Function to create EMG headers
def create_emg_headers(muscles_list):
    return [f"EMG_{muscle}" for muscle in muscles_list]

# Initialize the output directory
os.makedirs(standardized_output_path, exist_ok=True)

# List of subjects with malfunctioning right tibialis anterior sensor (anonymized, if needed, keep as is)
malfunctioning_subjects = {"AB04", "AB05", "AB06", "AB07", "AB08"}
shorter_trial = "s1x2d7x5"
unavailable_emgdata = {"AB09": "s0x8i2x5"}

# Iterate through each subject's data with a progress bar
for subject_name in tqdm(subject_data.keys(), desc="Processing subjects"):
    subject_trials = subject_data[subject_name]

    # Initialize the cumulative time offset for each subject
    cumulative_time_offset = 0

    # Initialize the subject DataFrame
    subject_df = pd.DataFrame()

    # Iterate through each trial with a nested progress bar
    for trial_name, trial_group in tqdm(subject_trials.items(), desc=f"Processing trials for {subject_name}", leave=False):
        if trial_name == "subjectdetails":
            continue

        # Skip the specific shorter trial
        if subject_name == "AB05" and trial_name == shorter_trial:
            continue

        # Skip the trial with unavailable emgdata
        if subject_name in unavailable_emgdata and trial_name == unavailable_emgdata[subject_name]:
            continue

        for emgdata_name, emgdata_group in trial_group.items():
            if emgdata_name != "emgdata":
                continue

            for emg_name, emg_group in emgdata_group.items():
                if emg_name != "emg":
                    continue

                for side_name, side_group in emg_group.items():
                    # Skip the right side for subjects with malfunctioning sensors
                    if side_name == "right" and subject_name in malfunctioning_subjects:
                        continue

                    unique_muscles = {"BF", "RF", "TA", "GC"}
                    emg_headers = create_emg_headers(unique_muscles)

                    # Define columns for the new DataFrame
                    columns = ['Time Stamp(s)'] + emg_headers + ['Mode', 'End_of_Recording']
                    side_df = pd.DataFrame(columns=columns)

                    # Determine the mode and assign corresponding number
                    if 'i0' in trial_name:
                        mode = 'Level Ground'  # LG Walking
                    elif 'd' in trial_name:
                        mode = 'Ramp Descent'  # Ramp Descent
                    elif 'i' in trial_name:
                        mode = 'Ramp Ascent'  # Ramp Ascent
                    else:
                        raise ValueError("Unknown trial mode")

                    # Initialize EMG data columns
                    emg_data = {f'EMG_{muscle}': np.zeros(6000) for muscle in unique_muscles}

                    # Save the EMG values
                    for channel_name, channel_group in side_group.items():
                        sequence = np.array(channel_group)
                        if sequence.ndim > 1:
                            sequence = sequence.flatten()  # Ensure the sequence is 1-dimensional
                        if len(sequence) > 6000:
                            sequence = sequence[:6000]
                        elif len(sequence) < 6000:
                            sequence = np.pad(sequence, (0, 6000 - len(sequence)), 'constant')
                        emg_data[f'EMG_{channel_name}'] = sequence

                    # Determine the length of the sequence
                    num_samples = len(sequence)
                    
                    # Assign the End_of_Recording value to 1 as the last value
                    eofr_list = np.zeros(6000)
                    eofr_list[-1] = 1

                    # Create a time stamp with increments of 0.010
                    time_stamps = np.arange(cumulative_time_offset, cumulative_time_offset + num_samples * 0.010, 0.010)[:6000]
                    cumulative_time_offset += num_samples * 0.010

                    # Set the mode for all rows in the trial
                    mode_data = np.full(6000, mode)

                    # Combine all columns into the trial DataFrame
                    trial_data = {
                        'Time Stamp(s)': time_stamps,
                        'Mode': mode_data,
                        'End_of_Recording': eofr_list
                    }
                    
                    trial_data.update(emg_data)

                    side_trial_df = pd.DataFrame(trial_data)

                    # Append the trial data to the side DataFrame
                    side_df = pd.concat([side_df, side_trial_df], ignore_index=True)

                    # Append the side DataFrame to the subject DataFrame
                    subject_df = pd.concat([subject_df, side_df], ignore_index=True)

    # Correct column names
    subject_df.rename(columns={'EMG_GC': 'EMG_MG'}, inplace=True)
    subject_df.rename(columns={'End_of_Recording?': 'End_of_Recording'}, inplace=True)


    # Correct mode values to standardized labels
    subject_df['Mode'] = subject_df['Mode'].replace({
        'Ramp Descent': 'ramp_descent', 
        'Ramp Ascent': 'ramp_ascent', 
        'Level Ground': 'level_ground_walking', 
        'Standing': 'standing', 
        'Stair Ascent': 'stair_ascent', 
        'Stair Descent': 'stair_descent'
    })


    # Add Patient ID Column (anonymized, only DS1_ prefix)
    subject_df['Patient_ID'] = f'DS1_{subject_name}'

    # Change any NaN values to nearest valid value
    subject_df.fillna(method='ffill', inplace=True)

    # Save the combined data for the subject to a separate CSV file
    subject_output_path = os.path.join(standardized_output_path, f'DS1_{subject_name}.csv')
    subject_df.to_csv(subject_output_path, index=False)

print("Data conversion completed.")

# %% [markdown]
# ## Preprocess Data 

# %% [markdown]
# ### 1. Resample Data to 1000Hz
# - **Objective:** Resample to the standardized Sampling rate of 1000Hz
# - **Procedure:**
#   - When **Upsampling** (e.g., from 200 Hz to 1000 Hz), choosing the right interpolation method is key. Common methods include linear interpolation, spline interpolation, or more advanced techniques like cubic splines or Lanczos interpolation. The choice of method depends on the desired accuracy and computational cost, with higher-order methods generally providing better signal fidelity.
#     - Use a signal processing library with a built in resampling function with optimized interpolation to maximize fidelity
#       - https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html#scipy.signal.resample_poly
#   - When **Downsampling** from a higher frequency (e.g., 2000 Hz to 1000 Hz), it's crucial to apply a low-pass filter (anti-aliasing filter) with a cutoff frequency just below the Nyquist frequency of the target sampling rate (in this case, 500 Hz). This prevents high-frequency components from folding back into the lower frequencies, which can distort the signal.
#     - Use an anti-aliasing filter (either IIR - infinite impulse response, or FIR - finite impulse response)
#     - To do this, use a signal procesing library with built in anti-aliasing
#       - https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.decimate.html#scipy.signal.decimate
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
from scipy import signal, interpolate
import os
import pandas as pd
import numpy as np


# Define directories (project-relative)
standardized_input_path = os.path.join(dataset_location, "2_standardized", "DS1_Embry")
processed_output_path = os.path.join(dataset_location, "3_preprocessed", "DS1_Embry")
os.makedirs(processed_output_path, exist_ok=True)

# List all CSV files in the directory and subdirectories
csv_files = [os.path.join(root, file) for root, _, files in os.walk(standardized_input_path) for file in files if file.endswith('.csv')]

# Initialize tqdm progress bar for file processing
for file_path in tqdm(csv_files, desc="Processing files"):
    # Load the raw data file to df
    df = pd.read_csv(file_path)

    # Check for NaNs after loading the CSV
    if df.isnull().values.any():
        print(f"NaN values present after loading CSV for file: {file_path}")

    emg_columns = [col for col in df.columns if 'EMG' in col]

    # Resample the EMG data
    resampled_data = {}
    for col in emg_columns:
        original_len = len(df[col])
        target_len = int(original_len * (1000 / 100))  # Calculate the target length for 1000Hz sampling rate
        resampled_data[col] = interpolate.interp1d(np.arange(original_len), df[col], kind='nearest')(np.linspace(0, original_len - 1, target_len))

        if np.isnan(resampled_data[col]).any():
            print(f"NaN values present after resampling in column {col} for file: {file_path}")

    # Create a new DataFrame for the resampled data
    resampled_df = pd.DataFrame(resampled_data)

    # Manually resample the 'Time', 'Mode', 'End_of_Recording', 'Patient_ID', and 'Transition' columns from 100Hz to 1000Hz
    resampled_df['Time Stamp(s)'] = np.arange(0, len(resampled_df) * 0.001, 0.001)[:len(resampled_df)]
    resampled_df['Mode'] = df['Mode'].ffill().repeat(10).reset_index(drop=True)[:len(resampled_df)]
    resampled_df['Patient_ID'] = df['Patient_ID'].ffill().repeat(10).reset_index(drop=True)[:len(resampled_df)]
    if 'Transition' in df.columns:
        resampled_df['Transition'] = df['Transition'].ffill().bfill().repeat(10).reset_index(drop=True)[:len(resampled_df)]
    resampled_df['End_of_Recording'] = df['End_of_Recording'].fillna(0).repeat(10).reset_index(drop=True)[:len(resampled_df)]

    # Check for NaNs after manual resampling
    if resampled_df.isnull().values.any():
        print(f"NaN values present after manual resampling for file: {file_path}")

    # Filter data 40-400 Hz bandpass filter for emg data
    bandpass_filter = signal.butter(10, [40, 400], 'bandpass', fs=1000, output='sos')
    notch_filter = signal.butter(10, [59, 61], 'bandstop', fs=1000, output='sos')
    
    for col in emg_columns:
        resampled_df[col] = signal.sosfilt(bandpass_filter, resampled_df[col])
        resampled_df[col] = signal.sosfilt(notch_filter, resampled_df[col])

    # Check for NaNs after filtering
    for col in emg_columns:
        if np.isnan(resampled_df[col]).any():
            print(f"NaN values present after filtering in column {col} for file: {file_path}")

    # Fully rectify the data
    for col in emg_columns:
        resampled_df[col] = np.abs(resampled_df[col])   

    # Normalization - mean dynamic method
    level_ground_df = resampled_df[resampled_df['Mode'].isin(['level_ground_walking', 'Level Ground'])]
    
    for col in emg_columns:
        mean_amplitude = level_ground_df[col].mean()
        resampled_df[col] = resampled_df[col] / mean_amplitude

    # Check for NaNs after normalization
    for col in emg_columns:
        if np.isnan(resampled_df[col]).any():
            print(f"NaN values present after normalization in column {col} for file: {file_path}")

    # Save the processed data to the processed_data_folder
    relative_path = os.path.relpath(file_path, standardized_input_path)
    new_file_path = os.path.join(processed_output_path, relative_path)

    os.makedirs(os.path.dirname(new_file_path), exist_ok=True)
    resampled_df.to_csv(new_file_path, index=False)

    print(f"Processed data saved to {new_file_path}")

# %% [markdown]
# ## Summarize Datasets Composition
#     

# %%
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
                
                # Update patient data count based on 'Patient_ID' column
                for patient_id, group in df.groupby('Patient_ID'):
                    if patient_id not in patient_counts:
                        patient_counts[patient_id] = 0
                    patient_counts[patient_id] += len(group)
                
                # Calculate the time span of this file
                time_span = df['Time Stamp(s)'].iloc[-1] - df['Time Stamp(s)'].iloc[0]
                total_time += time_span
                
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


