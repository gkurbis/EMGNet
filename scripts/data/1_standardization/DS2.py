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

warnings.simplefilter(action='ignore', category=FutureWarning)
gc.collect()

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

# %% [markdown]
# #### Creating File 1
# 
# 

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
dataset_input_path = os.path.join(dataset_location, "1_raw", "DS2_Hu")
standardized_output_path = os.path.join(dataset_location, "2_standardized", "DS2_Hu")

# Define muscle names to include
unique_muscles = ['BF', 'RF', 'TA', 'MG']
# unique_muscles = ['TA', 'RF', 'VL', 'SOL', 'ST', 'MG', 'BF']

# Define standardized labels for modes
standardized_mode_labels = {0: 'sitting', 1: 'level_ground_walking', 2: 'ramp_ascent', 3: 'ramp_descent', 4: 'stair_ascent', 5: "stair_descent", 6: 'standing'}

# Function to convert mode labels
def convert_labels(label, label_dict):
    return label_dict.get(label, 0)

# Ensure the output directory exists
os.makedirs(standardized_output_path, exist_ok=True)

# Iterate through each patient's data folder with a progress bar
for patient_folder in tqdm(os.listdir(dataset_input_path), desc="Processing patients"):
    patient_raw_path = os.path.join(dataset_input_path, patient_folder, 'Raw')
    patient_processed_path = os.path.join(dataset_input_path, patient_folder, 'Processed')
    
    if os.path.isdir(patient_raw_path) and os.path.isdir(patient_processed_path):
        all_data = []
        time_offset = 0
        
        for leg in ['Right', 'Left']:
            leg_input_files = [f for f in os.listdir(patient_raw_path) if f.endswith('_raw.csv')]
            
            # Add progress bar for each leg's files
            for file in tqdm(leg_input_files, desc=f"Processing {leg} leg files for {patient_folder}", leave=False):
                raw_file_path = os.path.join(patient_raw_path, file)
                processed_file_name = file.replace('_raw.csv', '_post.csv')
                processed_file_path = os.path.join(patient_processed_path, processed_file_name)
                
                if not os.path.exists(processed_file_path):
                    print(f"Processed file {processed_file_name} not found for {file}. Skipping.")
                    continue
                
                # Read Raw_Data
                raw_data = pd.read_csv(raw_file_path)
                
                # Extract relevant columns based on the leg and muscles
                emg_columns = [col for col in raw_data.columns if leg in col and any(muscle in col for muscle in unique_muscles)]
                emg_data = raw_data[emg_columns]
                
                # Rename EMG columns to match format
                emg_data.columns = [f'EMG_{col.split("_")[1]}' for col in emg_columns]
                
                # Generate Time Stamp
                if len(emg_data) > 0:
                    sampling_rate = 1000  # Assuming 1000Hz as the sampling rate
                    time_stamps = [(i + time_offset) / sampling_rate for i in range(len(emg_data))]
                    time_offset += len(emg_data)
                
                # Convert mode labels
                mode_data = raw_data['Mode'].apply(convert_labels, args=(standardized_mode_labels,))
                
                # Add end of recording marker
                end_of_recording = [0] * (len(raw_data) - 1) + [1]
                
                # Combine all columns into a single DataFrame
                combined_data = pd.DataFrame({
                    'Time Stamp(s)': time_stamps,
                    'Mode': mode_data,
                    'End of Recording': end_of_recording
                })
                
                combined_data = pd.concat([combined_data, emg_data], axis=1)
                all_data.append(combined_data)
        
        # Save combined data to a single CSV file for the patient
        if all_data:
            final_data = pd.concat(all_data, ignore_index=True)
            # Add patient ID column
            final_data['Patient_ID'] = f'DS2_{patient_folder}'
            output_file_path = os.path.join(standardized_output_path, f'DS2_{patient_folder}.csv')
            print(f"Saving file to {output_file_path}")
            final_data.to_csv(output_file_path, index=False, columns=[
                'Time Stamp(s)', 'EMG_BF', 'EMG_RF', 'EMG_TA', 'EMG_MG', 'End of Recording',
                'Mode', 'Patient_ID'
            ])
            print(f"File saved successfully for patient {patient_folder}")
        else:
            print(f"No data to save for patient {patient_folder}")
    else:
        print(f"Invalid directory for patient {patient_folder}")

print("Script execution completed.")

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
from scipy import signal


# Define directories (project-relative)
standardized_input_path = os.path.join(dataset_location, "2_standardized", "DS2_Hu")
processed_output_path = os.path.join(dataset_location, "3_preprocessed", "DS2_Hu")
os.makedirs(processed_output_path, exist_ok=True)

# List all CSV files in the directory and subdirectories
csv_files = [os.path.join(root, file) for root, _, files in os.walk(standardized_input_path) for file in files if file.endswith('.csv')]

# Initialize tqdm progress bar for file processing
for file_path in tqdm(csv_files, desc="Processing files"):
    # Load the raw data file to df
    df = pd.read_csv(file_path)

    # Filter data 40-400 Hz bandpass filter for emg data
    bandpass_filter = signal.butter(10, [40, 400], 'bandpass', fs=1000, output='sos')
    # Notch Filter at 60 Hz for the USA
    notch_filter = signal.butter(10, [59, 61], 'bandstop', fs=1000, output='sos')
    
    emg_columns = [col for col in df.columns if 'EMG' in col]
    for col in emg_columns:
        df[col] = signal.sosfilt(bandpass_filter, df[col])
        df[col] = signal.sosfilt(notch_filter, df[col])

    # Fully rectify the data
    for col in emg_columns:
        df[col] = np.abs(df[col])   

    # Normalization - mean dynamic method
    # Filter data for level ground walking modes
    level_ground_df = df[df['Mode'].isin(['level_ground_walking', 'Level Ground'])]
    
    for col in emg_columns:
        # Calculate the mean EMG amplitude for the current muscle
        mean_amplitude = level_ground_df[col].mean()
        df[col] = df[col] / mean_amplitude

    # Save the processed data to the processed_data_folder
    relative_path = os.path.relpath(file_path, standardized_input_path)
    new_file_path = os.path.join(processed_output_path, relative_path)

    os.makedirs(os.path.dirname(new_file_path), exist_ok=True)
    df.to_csv(new_file_path, index=False)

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


