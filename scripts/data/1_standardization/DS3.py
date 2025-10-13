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

# %%

# Define directories (project-relative)
dataset_input_path = os.path.join(dataset_location, "1_raw", "DS3_Camargo")
standardized_output_path = os.path.join(dataset_location, "2_standardized", "DS3_Camargo")

# Create the standardized data path if it doesn't exist
os.makedirs(standardized_output_path, exist_ok=True)

# List of patients
patients = [f for f in os.listdir(dataset_input_path) if os.path.isdir(os.path.join(dataset_input_path, f))]

# Function to find subfolder that isn't 'osimxml'
def find_mode_subfolders(patient_folder):
    subfolders = [f for f in os.listdir(patient_folder) if os.path.isdir(os.path.join(patient_folder, f))]
    return [sf for sf in subfolders if sf != 'osimxml']

# Function to process each patient
def process_patient(patient):
    print(f"Processing patient: {patient}")
    patient_folder = os.path.join(dataset_input_path, patient)
    mode_subfolders = find_mode_subfolders(patient_folder)

    combined_data = []
    
    for mode_subfolder in tqdm(mode_subfolders, desc=f"Processing modes for {patient}", leave=False):
        mode_path = os.path.join(patient_folder, mode_subfolder)
        mode_folders = [f for f in os.listdir(mode_path) if os.path.isdir(os.path.join(mode_path, f))]
        
        for mode in mode_folders:
            conditions_path = os.path.join(mode_path, mode, 'conditions')
            emg_path = os.path.join(mode_path, mode, 'emg')
            
            if os.path.exists(conditions_path) and os.path.exists(emg_path):
                conditions_files = [os.path.join(conditions_path, f) for f in os.listdir(conditions_path) if f.endswith('.csv')]
                emg_files = [os.path.join(emg_path, f) for f in os.listdir(emg_path) if f.endswith('.csv')]
                
                for cond_file, emg_file in zip(conditions_files, emg_files):
                    try:
                        conditions_df = pd.read_csv(cond_file)
                        emg_df = pd.read_csv(emg_file)
                    except Exception as e:
                        print(f"    Error reading files: {e}")
                        continue
                    
                    try:
                        # Perform merge with nearest matching
                        merged_df = pd.merge_asof(emg_df, conditions_df, on='Header', direction='nearest', tolerance=0.0025)
                        muscle_columns = [col for col in emg_df.columns if col != 'Header']
                        
                        # Reset the time stamps to start from zero for each segment
                        merged_df['Time Stamp(s)'] = merged_df['Header'] - merged_df['Header'].min()
                        
                        if mode.lower() == 'treadmill':
                            merged_df['Label'] = merged_df['Speed'].apply(lambda x: 'stand' if x == 0 else 'walk')
                        else:
                            merged_df['Label'] = merged_df['Label']

                        # Forward fill missing labels
                        merged_df['Label'] = merged_df['Label'].ffill()

                        merged_df['End_of_Recording'] = 0
                        merged_df.loc[merged_df.index[-1], 'End_of_Recording'] = 1
                        merged_df['Transitions'] = 0
                        
                        columns_to_keep = ['Time Stamp(s)'] + muscle_columns + ['Label', 'End_of_Recording', 'Transitions']
                        combined_data.append(merged_df[columns_to_keep])
                    except Exception as e:
                        print(f"    Error processing data: {e}")
                        continue

    if combined_data:
        try:
            result_df = pd.concat(combined_data, ignore_index=True)
            
            # Relabel the modes
            def relabel_modes(row):
                label = row['Label']
                if label == 'idle' or label == 'stand':
                    return 'standing'
                elif label == 'walk' or label == 'turn 1' or label == 'turn 2':
                    return 'level_ground_walking'
                elif label == 'rampascent':
                    return 'ramp_ascent'
                elif label == 'rampdescent':
                    return 'ramp_descent'
                elif label == 'stairascent':
                    return 'stair_ascent'
                elif label == 'stairdescent':
                    return 'stair_descent'
                return label
            result_df['Label'] = result_df.apply(relabel_modes, axis=1)

            # Relabel the muscles to match the metadata
            def relabel_muscles(col):
                if col == 'gastrocmed':
                    return 'EMG_MG'
                elif col == 'tibialisanterior':
                    return 'EMG_TA'
                elif col == 'soleus':
                    return 'EMG_SOL'
                elif col == 'vastusmedialis':
                    return 'EMG_VM'
                elif col == 'vastuslateralis':
                    return 'EMG_VL'
                elif col == 'rectusfemoris':
                    return 'EMG_RF'
                elif col == 'bicepsfemoris':
                    return 'EMG_BF'
                elif col == 'semitendinosus':
                    return 'EMG_ST'
                elif col == 'gracilis':
                    return 'EMG_GR'
                elif col == 'gluteusmedius':
                    return 'EMG_GMx'
                elif col == 'rightexternaloblique':
                    return 'EMG_EO'
                return col
            result_df.rename(columns=relabel_muscles, inplace=True)

            # Add patient ID column
            result_df['Patient_ID'] = f'DS3_{patient_folder}'
            
            # Handle sequence relabeling and Transitions
            def handle_sequences(df, old_label, new_labels):
                indices = df.index[df['Label'] == old_label].tolist()
                half = len(indices) // 2
                df.loc[indices[:half], 'Label'] = new_labels[0]
                df.loc[indices[half:], 'Label'] = new_labels[1]
                df.loc[indices, 'Transitions'] = 1

            handle_sequences(result_df, 'stand-walk', ['standing', 'level_ground_walking'])
            handle_sequences(result_df, 'walk-stand', ['level_ground_walking', 'standing'])
            handle_sequences(result_df, 'walk-rampascent', ['level_ground_walking', 'ramp_ascent'])
            handle_sequences(result_df, 'rampascent-walk', ['ramp_ascent', 'level_ground_walking'])
            handle_sequences(result_df, 'walk-rampdescent', ['level_ground_walking', 'ramp_descent'])
            handle_sequences(result_df, 'rampdescent-walk', ['ramp_descent', 'level_ground_walking'])
            handle_sequences(result_df, 'stairdescent-walk', ['stair_descent', 'level_ground_walking'])
            handle_sequences(result_df, 'walk-stairdescent', ['level_ground_walking', 'stair_descent'])
            handle_sequences(result_df, 'stairascent-walk', ['stair_ascent', 'level_ground_walking'])
            handle_sequences(result_df, 'walk-stairascent', ['level_ground_walking', 'stair_ascent'])

            # rename 'Label' to 'Mode'
            result_df.rename(columns={'Label': 'Mode'}, inplace=True)
            
            output_path = os.path.join(standardized_output_path, f'DS3_{patient}.csv')
            result_df.to_csv(output_path, index=False)
            print(f"  Data for patient {patient} saved to {output_path}")
        except Exception as e:
            print(f"  Error saving data for patient {patient}: {e}")

# Process all patients with a progress bar
for patient in tqdm(patients, desc="Processing patients"):
    process_patient(patient)

print("Data processing complete.")


# %% [markdown]
# ## Preprocess Data 

# %% [markdown]
# ### 1. Band-Pass Filter EMG Data
# - **Objective:** Remove noise and artifacts outside the 20-500Hz range.
# - **Procedure:**
#   - Use a 4th order Butterworth band-pass filter.
#   - Apply the filter to each EMG column.
# 
# ### 2. Adjust Sampling Rate
# - **Objective:** Ensure all data is sampled at 1000Hz.
# - **Procedure:**
#   - If the current sampling rate is less than 1000Hz, interpolate the data to 1000Hz.
#   - If the current sampling rate is greater than 1000Hz, downsample the data to 1000Hz.
#   - Update the time stamps accordingly.
# 
# ### 3. Rectify EMG Data
# - **Objective:** Convert all EMG signal values to positive by taking the absolute value.
# - **Procedure:** Identify EMG columns and apply absolute value transformation.
# 
# ### 4. Min-Max Normalize EMG Data
# - **Objective:** Scale the EMG signals to a range of [0, 1].
# - **Procedure:** Identify EMG columns and apply Min-Max normalization formula.
# 

# %%

# Define directories (project-relative)
standardized_input_path = os.path.join(dataset_location, "2_standardized", "DS3_Camargo")
processed_output_path = os.path.join(dataset_location, "3_preprocessed", "DS3_Camargo")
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


