# Import all necessary libraries
import os
import gc
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import seaborn as sns
from tqdm import tqdm
from scipy import signal
from scipy.io import loadmat

warnings.simplefilter(action='ignore', category=FutureWarning)
gc.collect()

# --- DATASET LOCATION SETUP ---
# Use project-relative paths only
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
dataset_location = os.path.join(project_root, 'data')
print(f"Using dataset location: {dataset_location}")

# %% [markdown]
# ## Standardize Dataset 

# %%

# Define directories (project-relative)
dataset_input_path = os.path.join(dataset_location, "1_raw", "DS4_Wang", "Processed Data")
standardized_output_path = os.path.join(dataset_location, "2_standardized", "DS4_Wang")

# Create the standardized data directory if it does not exist    
os.makedirs(standardized_output_path, exist_ok=True)   

# Initialize a list to store the processed rows
processed_rows = []

# Loop over each patient folder with a progress bar
for patient_name in tqdm(os.listdir(dataset_input_path), desc="Processing patients"):
    patient_path = os.path.join(dataset_input_path, patient_name)
    
    # Check if the path is a directory
    if os.path.isdir(patient_path):
        # Open the corresponding folder
        patient_data_folder = os.path.join(patient_path, patient_name)
        
        # Loop through files in the patient folder
        combined_channels = None
        for file in os.listdir(patient_data_folder):
            # only include the walking files
            if file.startswith(patient_name) and file.endswith('.mat') and ('walk' in file):
                mat_file_path = os.path.join(patient_data_folder, file)
                
                # Load the .mat file
                mat_data = loadmat(mat_file_path, struct_as_record=False, squeeze_me=True)
                
                # Extract information from Datastr.EMG
                datastr = mat_data.get('Datastr', None)
                if datastr is not None and hasattr(datastr, 'EMG'):
                    datastr_emg = datastr.EMG
                    
                    # Use the provided data_label_raw directly
                    data_label = ["soleus_r", "med_gas_r", "lat_gas_r", "tib_ant_r", "semimem_r", "bifemlh_r", "vas_lat_r", "rect_fem_r", "vas_med_r"]
                    channels = getattr(datastr_emg, 'Channels', None)

                    df = pd.DataFrame(channels, columns=data_label)
                    if combined_channels is None:
                        combined_channels = df
                    else:
                        combined_channels = pd.concat([combined_channels, df], ignore_index=True)

                # populate the 'End_of_Recording' column, this should have 0 for all except the last row which should have 1
                if combined_channels is not None:
                    combined_channels['End_of_Recording'] = 0
                    combined_channels.loc[combined_channels.index[-1], 'End_of_Recording'] = 1


        # Save the combined channels data to a CSV file
        if combined_channels is not None:
            # Define the output CSV file path
            output_csv_file = os.path.join(standardized_output_path, f'DS4_{patient_name}.csv')

            # Rename the columns to standardized names
            combined_channels.rename(columns={
                'soleus_r': 'EMG_SOL',
                'med_gas_r': 'EMG_MG',
                'lat_gas_r': 'EMG_LG',
                'tib_ant_r': 'EMG_TA',
                'semimem_r': 'EMG_SB',
                'bifemlh_r': 'EMG_BF',
                'vas_lat_r': 'EMG_VL',
                'rect_fem_r': 'EMG_RF',
                'vas_med_r': 'EMG_VM'
            }, inplace=True)

            # Add the patient name as a column
            combined_channels.insert(0, 'Patient_ID', f'DS_{patient_name}')

            # Add a 'Mode'. For this dataset it's all 'level_ground_walking'
            combined_channels.insert(1, 'Mode', 'level_ground_walking')

            # Add 'Time Stamp(s)' column using the sampling rate 2048Hz, starting at 9 seconds
            combined_channels.insert(1, 'Time Stamp(s)', np.arange(9, 9 + combined_channels.shape[0] / 2048, 1/2048))
            
            # Save the DataFrame to a CSV file
            combined_channels.to_csv(output_csv_file, index=False)
            print(f"CSV file '{output_csv_file}' created successfully.")
        else:
            print(f"No valid .mat files found for patient {patient_name}.")

print("Data processing complete.")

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

# Define directories (project-relative)
standardized_input_path = os.path.join(dataset_location, "2_standardized", "DS4_Wang")
processed_output_path = os.path.join(dataset_location, "3_preprocessed", "DS4_Wang")
os.makedirs(processed_output_path, exist_ok=True)

# List all CSV files in the directory and subdirectories
csv_files = [os.path.join(root, file) for root, _, files in os.walk(standardized_input_path) for file in files if file.endswith('.csv')]

# Initialize tqdm progress bar for file processing
for file_path in tqdm(csv_files, desc="Processing files"):
    # Load the raw data file to df
    df = pd.read_csv(file_path)

    # Check for NaNs after loading the CSV
    if df.isnull().values.any():
        df.fillna(method='ffill', inplace=True)
        print(f"NaN values present after loading CSV for file, replaced with nearest value: {file_path}")

    emg_columns = [col for col in df.columns if 'EMG' in col]

    # Resample the EMG data from 2048Hz to 1000Hz using signal.decimate
    resampled_data = {}
    for col in emg_columns:
        downsample_factor = int(2048 / 1000)  # Calculate the downsampling factor
        resampled_data[col] = signal.decimate(df[col], downsample_factor, ftype='fir', zero_phase=True)

        if np.isnan(resampled_data[col]).any():
            print(f"NaN values present after resampling in column {col} for file: {file_path}")

    # Create a new DataFrame for the resampled data
    resampled_df = pd.DataFrame(resampled_data)

    # Resample the 'Time Stamp(s)' column
    resampled_df['Time Stamp(s)'] = np.arange(0, len(resampled_df) * 0.001, 0.001)[:len(resampled_df)]

    # Align the 'Mode', 'Patient_ID', 'Transition', 'End_of_Recording' with the new time stamps
    resampled_df['Mode'] = pd.cut(resampled_df['Time Stamp(s)'], bins=len(df), labels=df['Mode'], ordered=False)
    resampled_df['Patient_ID'] = pd.cut(resampled_df['Time Stamp(s)'], bins=len(df), labels=df['Patient_ID'], ordered=False)
    if 'Transition' in df.columns:
        resampled_df['Transition'] = pd.cut(resampled_df['Time Stamp(s)'], bins=len(df), labels=df['Transition'].ffill().bfill(), ordered=False)
    resampled_df['End_of_Recording'] = pd.cut(resampled_df['Time Stamp(s)'], bins=len(df), labels=df['End_of_Recording'].fillna(0), ordered=False)

    # Convert categorical columns back to their original dtype
    resampled_df['Mode'] = resampled_df['Mode'].astype(df['Mode'].dtype)
    resampled_df['Patient_ID'] = resampled_df['Patient_ID'].astype(df['Patient_ID'].dtype)
    if 'Transition' in df.columns:
        resampled_df['Transition'] = resampled_df['Transition'].astype(df['Transition'].dtype)
    resampled_df['End_of_Recording'] = resampled_df['End_of_Recording'].astype(df['End_of_Recording'].dtype)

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


