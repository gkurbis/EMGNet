
# All imports at the very top, deduplicated and PEP 8 compliant
import os
import gc
 
import warnings
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from scipy.signal import butter, filtfilt
 
from scipy.interpolate import interp1d
 
 
 
 

# --- DATASET LOCATION SETUP ---
# Use project-relative paths only
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
dataset_location = os.path.join(project_root, 'data')
print(f"Using dataset location: {dataset_location}")

# Define directories for each dataset (project-relative)
fully_processed_input_path = os.path.join(dataset_location, "4_fully_processed")
windowed_output_path = os.path.join(dataset_location, "5_windowed")
npz_output_path = os.path.join(windowed_output_path, "combined_windowed_data.npz")
temp_chunks_folder = os.path.join(windowed_output_path, "individual_datasets")

# Ensure directories exist
os.makedirs(windowed_output_path, exist_ok=True)
os.makedirs(temp_chunks_folder, exist_ok=True)

warnings.simplefilter(action='ignore', category=FutureWarning)
gc.collect()

def window_data_np(h5_filepath, window_size=250, overlap_size=30):
    windows = []
    labels = []
    patient_ids = []
    # Read data from the HDF5 file
    with h5py.File(h5_filepath, 'r') as f:
        for key in f.keys():
            dataset = f[key][:]
            subject_id = key
            emg_data = dataset[:, 0:4]
            mode_data = dataset[:, 4].astype(int)
            end_of_trail_markers = dataset[:, 5].astype(int)
            max_sequence_length = len(emg_data)
            step_size = window_size - overlap_size
            num_windows = (max_sequence_length - window_size) // step_size + 1
            for i in range(num_windows):
                start_index = i * step_size
                end_index = start_index + window_size
                if end_index <= max_sequence_length:
                    emg_window = emg_data[start_index:end_index]
                    label = mode_data[end_index - 1]
                    if end_of_trail_markers[start_index:end_index].any() != 1 and 0 <= label <= 5:
                        windows.append(emg_window)
                        labels.append(label)
                        patient_ids.append(subject_id)
            del emg_data, mode_data, end_of_trail_markers
            gc.collect()
    return np.array(windows), np.array(labels), np.array(patient_ids)

def save_to_temp(chunk_data, chunk_labels, chunk_patient_ids, file_idx):
    """Save chunk data for each file to temporary npz files."""
    np.savez(os.path.join(temp_chunks_folder, f"dataset_{file_idx}.npz"),
             data=chunk_data,
             labels=chunk_labels,
             patient_ids=chunk_patient_ids)

def load_and_concatenate(temp_folder):
    """Load all chunks from temporary files and concatenate."""
    data_arrays = []
    label_arrays = []
    patient_id_arrays = []

    for file in sorted(os.listdir(temp_folder)):
        if file.endswith(".npz"):
            with np.load(os.path.join(temp_folder, file), mmap_mode='r') as data:  # Use memory mapping to reduce memory usage
                data_arrays.append(data['data'])
                label_arrays.append(data['labels'])
                patient_id_arrays.append(data['patient_ids'])

    return (np.concatenate(data_arrays, axis=0),
            np.concatenate(label_arrays, axis=0),
            np.concatenate(patient_id_arrays, axis=0))

combined_npz_path = os.path.join(windowed_output_path, "combined_windowed_data.npz")

file_list = [filename for filename in os.listdir(fully_processed_input_path) if filename.endswith('.h5')]
for idx, filename in enumerate(tqdm(file_list, desc="Processing .h5 files")):
    h5_filepath = os.path.join(fully_processed_input_path, filename)
    windowed_data, labels, patient_ids = window_data_np(h5_filepath, window_size=250, overlap_size=30)
    save_to_temp(windowed_data, labels, patient_ids, idx)
    del windowed_data, labels, patient_ids
    gc.collect()

print("Loading and concatenating all chunks from temp folder...")
all_windows, all_labels, all_patient_ids = load_and_concatenate(temp_chunks_folder)

print("Saving final concatenated data to NPZ file...")
np.savez(npz_output_path, data=all_windows, labels=all_labels, patient_ids=all_patient_ids)
print("Data saved successfully to NPZ.")

# All imports at the very top, deduplicated and PEP 8 compliant


warnings.simplefilter(action='ignore', category=FutureWarning)
gc.collect()


# --- DATASET LOCATION SETUP ---
# Use project-relative paths only
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
dataset_location = os.path.join(project_root, 'data')
print(f"Using dataset location: {dataset_location}")



# Define directories for each dataset (project-relative)
fully_processed_input_path = os.path.join(dataset_location, "4_fully_processed")
windowed_output_path = os.path.join(dataset_location, "5_windowed")
npz_output_path = os.path.join(windowed_output_path, "combined_windowed_data.npz")
temp_chunks_folder = os.path.join(windowed_output_path, "individual_datasets")

# Ensure directories exist
os.makedirs(windowed_output_path, exist_ok=True)
os.makedirs(temp_chunks_folder, exist_ok=True)

def save_to_temp(chunk_data, chunk_labels, chunk_patient_ids, file_idx):
    """Save chunk data for each file to temporary npz files."""
    np.savez(os.path.join(temp_chunks_folder, f"dataset_{file_idx}.npz"),
             data=chunk_data,
             labels=chunk_labels,
             patient_ids=chunk_patient_ids)

def load_and_concatenate(temp_folder):
    """Load all chunks from temporary files and concatenate."""
    data_arrays = []
    label_arrays = []
    patient_id_arrays = []

    for file in sorted(os.listdir(temp_folder)):
        if file.endswith(".npz"):
            with np.load(os.path.join(temp_folder, file), mmap_mode='r') as data:  # Use memory mapping to reduce memory usage
                data_arrays.append(data['data'])
                label_arrays.append(data['labels'])
                patient_id_arrays.append(data['patient_ids'])

    return (np.concatenate(data_arrays, axis=0),
            np.concatenate(label_arrays, axis=0),
            np.concatenate(patient_id_arrays, axis=0))

def window_data_np(h5_filepath, window_size=250, overlap_size=30):
    windows = []
    labels = []
    patient_ids = []

    # Read data from the HDF5 file
    with h5py.File(h5_filepath, 'r') as f:
        EMG_list = ['EMG_RF', 'EMG_BF', 'EMG_TA', 'EMG_MG']

        # Define a moving average filter function
        def moving_average_filter(data, window_size=5):
            cumsum_vec = np.cumsum(np.insert(data, 0, 0, axis=0), axis=0) 
            return (cumsum_vec[window_size:] - cumsum_vec[:-window_size]) / window_size

        # Dataset Summary
        def plot_dataset_summary(combined_npz_path):
            # Load the combined data from the .npz file
            with np.load(combined_npz_path) as data:
                emg_data = data['data']  # EMG data array, shape (num_samples, 250, 4)
                labels = data['labels']  # Mode data array, shape (num_samples,)
                patient_ids = data['patient_ids'].astype(str)  # Convert Patient ID to string for compatibility

            # Flatten the EMG data from (num_samples, 250, 4) to (num_samples, 1000)
            num_samples = emg_data.shape[0]
            emg_data_flattened = emg_data.reshape(num_samples, -1)

            # Create a DataFrame with flattened EMG data, labels, and patient IDs
            df = pd.DataFrame(emg_data_flattened, columns=[f'EMG_TA_{i}' for i in range(emg_data_flattened.shape[1])])
            df['Mode'] = labels
            df['Patient_ID'] = patient_ids

            # Plot an example of smoothed EMG signals from each dataset
            unique_datasets = {pid.split('_')[0] for pid in patient_ids}  # Identify unique datasets by prefix

            for dataset in unique_datasets:
                # Select the first patient from each dataset
                example_patient = df[df['Patient_ID'].str.startswith(dataset)].iloc[0]
                emg_example = example_patient.iloc[:1000].values.reshape(250, 4)

                # Apply moving average filter to the EMG data
                emg_smoothed = moving_average_filter(emg_example, window_size=5)

                # Plot each channel with smoothing applied
                plt.figure(figsize=(10, 6))
                for channel in range(emg_smoothed.shape[1]):
                    plt.plot(emg_smoothed[:, channel], label=f'{EMG_list[channel]}')
                plt.title(f"Smoothed EMG signals example from {dataset}")
                plt.xlabel("Time (ms)")
                plt.ylabel("Amplitude")
                plt.legend()
                plt.show()

        # Plot Dataset Summary
        plot_dataset_summary(combined_npz_path)
print("Saving final concatenated data to NPZ file...")
np.savez(npz_output_path, data=all_windows, labels=all_labels, patient_ids=all_patient_ids)
print("Data saved successfully to NPZ.")


# Define file paths (project-relative)
combined_npz_path = os.path.join(windowed_output_path, "combined_windowed_data.npz")

# Dataset Summary
def plot_dataset_summary(combined_npz_path):
    # Load the combined data from the .npz file
    with np.load(combined_npz_path) as data:
        emg_data = data['data']  # EMG data array, shape (num_samples, 250, 4)
        labels = data['labels']  # Mode data array, shape (num_samples,)
        patient_ids = data['patient_ids'].astype(str)  # Convert Patient ID to string for compatibility

    # Print the number of samples
    print(f"Number of samples: {len(emg_data)}")
    # Print total time in minutes
    print(f"Total time: {len(emg_data) * 250 / (1000*60)} minutes")

    mode_counts = {}
    total_time = 0
    patient_counts = {}
    dataset_counts = {}

    # Flatten the EMG data from (num_samples, 250, 4) to (num_samples, 1000)
    num_samples = emg_data.shape[0]
    emg_data_flattened = emg_data.reshape(num_samples, -1)

    # Create a DataFrame with flattened EMG data, labels, and patient IDs
    df = pd.DataFrame(emg_data_flattened, columns=[f'EMG_TA_{i}' for i in range(emg_data_flattened.shape[1])])
    df['Mode'] = labels
    df['Patient_ID'] = patient_ids


    EMG_list = ['EMG_RF', 'EMG_BF', 'EMG_TA', 'EMG_MG']

    # Define a moving average filter function
    def moving_average_filter(data, window_size=5):
        cumsum_vec = np.cumsum(np.insert(data, 0, 0, axis=0), axis=0) 
        return (cumsum_vec[window_size:] - cumsum_vec[:-window_size]) / window_size

    # Dataset Summary
    def plot_dataset_summary(combined_npz_path):
        # Load the combined data from the .npz file
        with np.load(combined_npz_path) as data:
            emg_data = data['data']  # EMG data array, shape (num_samples, 250, 4)
            labels = data['labels']  # Mode data array, shape (num_samples,)
            patient_ids = data['patient_ids'].astype(str)  # Convert Patient ID to string for compatibility

        # Flatten the EMG data from (num_samples, 250, 4) to (num_samples, 1000)
        num_samples = emg_data.shape[0]
        emg_data_flattened = emg_data.reshape(num_samples, -1)

        # Create a DataFrame with flattened EMG data, labels, and patient IDs
        df = pd.DataFrame(emg_data_flattened, columns=[f'EMG_TA_{i}' for i in range(emg_data_flattened.shape[1])])
        df['Mode'] = labels
        df['Patient_ID'] = patient_ids

        # Plot an example of smoothed EMG signals from each dataset
        unique_datasets = {pid.split('_')[0] for pid in patient_ids}  # Identify unique datasets by prefix

        for dataset in unique_datasets:
            # Select the first patient from each dataset
            example_patient = df[df['Patient_ID'].str.startswith(dataset)].iloc[0]
            emg_example = example_patient.iloc[:1000].values.reshape(250, 4)

            # Apply moving average filter to the EMG data
            emg_smoothed = moving_average_filter(emg_example, window_size=5)

            # Plot each channel with smoothing applied
            plt.figure(figsize=(10, 6))
            for channel in range(emg_smoothed.shape[1]):
                plt.plot(emg_smoothed[:, channel], label=f'{EMG_list[channel]}')
            plt.title(f"Smoothed EMG signals example from {dataset}")
            plt.xlabel("Time (ms)")
            plt.ylabel("Amplitude")
            plt.legend()
            plt.show()

    # Calculate patient and dataset distributions
    patient_counts = df['Patient_ID'].value_counts().sort_index()
    patient_df = pd.DataFrame({'Patient_ID': patient_counts.index, 'Data Points': patient_counts.values})
    patient_df['Percentage'] = (patient_df['Data Points'] / patient_df['Data Points'].sum()) * 100

    dataset_counts = df['Patient_ID'].apply(lambda x: x.split('_')[0]).value_counts().sort_index()
    dataset_df = pd.DataFrame({'Dataset_ID': dataset_counts.index, 'Data Points': dataset_counts.values})
    dataset_df['Percentage'] = (dataset_df['Data Points'] / dataset_df['Data Points'].sum()) * 100

    # Pie chart for patient data distribution with white labels
    plt.subplot(2, 2, 3)
    wedges, texts, autotexts = plt.pie(
        patient_df['Percentage'],
        labels=patient_df['Patient_ID'],
        autopct=lambda p: f'{p:.1f}%',
        startangle=140
    )
    plt.title('Patient Data Distribution', color='white', fontsize=20)
    plt.setp(texts, color='white', fontsize=10)       # Set Patient_ID labels to white
    plt.setp(autotexts, color='black', fontsize=10)   # Set percentage labels to black

    # Pie chart for dataset distribution with white labels
    plt.subplot(2, 2, 4)
    wedges, texts, autotexts = plt.pie(
        dataset_df['Percentage'],
        labels=dataset_df['Dataset_ID'],
        autopct=lambda p: f'{p:.1f}%',
        startangle=140
    )
    plt.title('Data Distribution by Dataset ID', color='white', fontsize=20)
    plt.setp(texts, color='white', fontsize=10)       # Set Dataset_ID labels to white
    plt.setp(autotexts, color='black', fontsize=10)   # Set percentage labels to black

    plt.tight_layout()
    plt.show()

    print(f'Total Time in Dataset: {total_time / 60:.2f} minutes')
    print(f'Total number of patients: {len(patient_df)}')
    print("Distribution of data points per patient:")
    print(patient_df)

# Plot Dataset Summary
plot_dataset_summary(combined_npz_path)

# %% [markdown]
# ## Visualization of Data

# %%

# Use the same combined_npz_path as above (project-relative, not hardcoded)
combined_npz_path = os.path.join(dataset_location, "5_windowed", "combined_windowed_data.npz")

EMG_list = ['EMG_RF', 'EMG_BF', 'EMG_TA', 'EMG_MG']

# Define a moving average filter function
def moving_average_filter(data, window_size=5):
    cumsum_vec = np.cumsum(np.insert(data, 0, 0, axis=0), axis=0) 
    return (cumsum_vec[window_size:] - cumsum_vec[:-window_size]) / window_size

# Dataset Summary
def plot_dataset_summary(combined_npz_path):
    # Load the combined data from the .npz file
    with np.load(combined_npz_path) as data:
        emg_data = data['data']  # EMG data array, shape (num_samples, 250, 4)
        labels = data['labels']  # Mode data array, shape (num_samples,)
        patient_ids = data['patient_ids'].astype(str)  # Convert Patient ID to string for compatibility

    # Flatten the EMG data from (num_samples, 250, 4) to (num_samples, 1000)
    num_samples = emg_data.shape[0]
    emg_data_flattened = emg_data.reshape(num_samples, -1)

    # Create a DataFrame with flattened EMG data, labels, and patient IDs
    df = pd.DataFrame(emg_data_flattened, columns=[f'EMG_TA_{i}' for i in range(emg_data_flattened.shape[1])])
    df['Mode'] = labels
    df['Patient_ID'] = patient_ids

    # Plot an example of smoothed EMG signals from each dataset
    unique_datasets = {pid.split('_')[0] for pid in patient_ids}  # Identify unique datasets by prefix

    for dataset in unique_datasets:
        # Select the first patient from each dataset
        example_patient = df[df['Patient_ID'].str.startswith(dataset)].iloc[0]
        emg_example = example_patient.iloc[:1000].values.reshape(250, 4)

        # Apply moving average filter to the EMG data
        emg_smoothed = moving_average_filter(emg_example, window_size=5)

        # Plot each channel with smoothing applied
        plt.figure(figsize=(10, 6))
        for channel in range(emg_smoothed.shape[1]):
            plt.plot(emg_smoothed[:, channel], label=f'{EMG_list[channel]}')
        plt.title(f"Smoothed EMG signals example from {dataset}")
        plt.xlabel("Time (ms)")
        plt.ylabel("Amplitude")
        plt.legend()
        plt.show()

# Plot Dataset Summary
plot_dataset_summary(combined_npz_path)


# Split Dataset into Train, Validation and Test Sets
# This should be done with random splits

# Define input and output paths (project-relative)
data_splits_output = os.path.join(windowed_output_path, "Data_Splits")
train_npz_output = os.path.join(data_splits_output, "train_data.npz")
val_npz_output = os.path.join(data_splits_output,  "val_data.npz")
test_npz_output = os.path.join(data_splits_output,  "test_data.npz")
os.makedirs(data_splits_output, exist_ok=True)

combined_npz_input = combined_npz_path

# Load the npz dataset file
npz_data = np.load(combined_npz_input)

# Extract the data and labels
data = npz_data['data']
labels = npz_data['labels']
patient_ids = npz_data['patient_ids']

# Index the data so the data and labels are shuffled in the same way
index = np.arange(data.shape[0])

# Set random seed for reproducibility
np.random.seed(42)

# Shuffle the indices
np.random.shuffle(index)

# Define split ratios
train_ratio = 0.80
val_ratio = 0.035
test_ratio = 0.165

# Calculate the number of samples in each set
num_samples = data.shape[0]
train_size = int(train_ratio * num_samples)
val_size = int(val_ratio * num_samples)

# Split the indices
train_indices = index[:train_size]
val_indices = index[train_size:train_size + val_size]
test_indices = index[train_size + val_size:]

# Split the data, labels, and patient_ids into train, validation, and test sets
train_data, train_labels, train_patient_ids = data[train_indices], labels[train_indices], patient_ids[train_indices]
val_data, val_labels, val_patient_ids = data[val_indices], labels[val_indices], patient_ids[val_indices]
test_data, test_labels, test_patient_ids = data[test_indices], labels[test_indices], patient_ids[test_indices]

# Save the splits to npz files
np.savez(train_npz_output, data=train_data, labels=train_labels, patient_ids=train_patient_ids)
np.savez(val_npz_output, data=val_data, labels=val_labels, patient_ids=val_patient_ids)
np.savez(test_npz_output, data=test_data, labels=test_labels, patient_ids=test_patient_ids)

print("Data splits saved successfully!")


# Define file paths (project-relative)
train_npz_path = os.path.join(data_splits_output, "train_data.npz")
val_npz_path = os.path.join(data_splits_output,  "val_data.npz")
test_npz_path = os.path.join(data_splits_output,  "test_data.npz")

# Dataset Summary
def plot_dataset_summary(combined_npz_path):
    # Load the combined data from the .npz file
    with np.load(combined_npz_path) as data:
        emg_data = data['data']  # EMG data array, shape (num_samples, 250, 4)
        labels = data['labels']  # Mode data array, shape (num_samples,)
        patient_ids = data['patient_ids'].astype(str)  # Convert Patient ID to string for compatibility

    # Print the number of samples
    print(f"Number of samples: {len(emg_data)}")
    # Print total time in minutes
    print(f"Total time: {len(emg_data) * 250 / (1000*60)} minutes")

    mode_counts = {}
    total_time = 0
    patient_counts = {}
    dataset_counts = {}

    # Flatten the EMG data from (num_samples, 250, 4) to (num_samples, 1000)
    num_samples = emg_data.shape[0]
    emg_data_flattened = emg_data.reshape(num_samples, -1)

    # Create a DataFrame with flattened EMG data, labels, and patient IDs
    df = pd.DataFrame(emg_data_flattened, columns=[f'EMG_TA_{i}' for i in range(emg_data_flattened.shape[1])])
    df['Mode'] = labels
    df['Patient_ID'] = patient_ids

    # Process each patient
    for patient_id, group in df.groupby('Patient_ID'):
        # Update patient data count
        if patient_id not in patient_counts:
            patient_counts[patient_id] = 0
        patient_counts[patient_id] += len(group)

        # Extract dataset ID prefix and update dataset count
        dataset_id = patient_id.split('_')[0]
        if dataset_id not in dataset_counts:
            dataset_counts[dataset_id] = 0
        dataset_counts[dataset_id] += len(group)

        # Calculate the time span based on data sampling rate (assuming 1000Hz)
        total_time += len(group) * 250 / 1000  # Total time in seconds (250 samples per window at 1000Hz)

        # Count the occurrences of each mode
        for mode in group['Mode'].unique():
            mode_time = group[group['Mode'] == mode].shape[0]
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

    # Convert dataset counts to DataFrame and calculate percentages
    dataset_df = pd.DataFrame(list(dataset_counts.items()), columns=['Dataset_ID', 'Data Points'])
    dataset_df['Percentage'] = (dataset_df['Data Points'] / dataset_df['Data Points'].sum()) * 100

    # Plot Mode distribution, Patient data distribution, and Dataset source distribution
    plt.figure(figsize=(15, 12))

    # Bar plot of Mode distribution
    plt.subplot(2, 2, 1)
    sns.barplot(x='Mode', y='Count', data=mode_df)
    plt.title('Distribution of Modes', fontsize=16)

    # Pie chart of Mode distribution
    plt.subplot(2, 2, 2)
    plt.pie(mode_df['Percentage'], labels=mode_df['Mode'], autopct='%1.1f%%', startangle=140)
    plt.title('Percentage of Each Mode', fontsize=16)

    # Pie chart for patient data distribution
    plt.subplot(2, 2, 3)
    plt.pie(patient_df['Percentage'], labels=patient_df['Patient_ID'], autopct='%1.1f%%', startangle=140)
    plt.title('Patient Data Distribution', fontsize=16)

    # Pie chart for dataset distribution based on Dataset ID prefix
    plt.subplot(2, 2, 4)
    plt.pie(dataset_df['Percentage'], labels=dataset_df['Dataset_ID'], autopct='%1.1f%%', startangle=140)
    plt.title('Data Distribution by Dataset ID', fontsize=16)

    plt.tight_layout()
    plt.show()

    # Print total time
    print(f'Total Time in Dataset: {total_time / 60:.2f} minutes')

    # Print patient data distribution
    print(f'Total number of patients: {len(patient_counts)}')
    print("Distribution of data points per patient:")
    print(patient_df)

# Plot Train Dataset Summary
plot_dataset_summary(train_npz_path)
# Plot Val Dataset Summary
plot_dataset_summary(val_npz_path)
# Plot Test Dataset Summary
plot_dataset_summary(test_npz_path)

# ...existing code...

# %%


# Generate sparse data points (originally sampled at 10 points over the range 0-10)
x_original = np.linspace(0, 10, 10)
y_original = np.sin(x_original)

# Resampling (upsampling using cubic interpolation)
x_upsampled = np.linspace(0, 10, 100)  # Upscale to 100 points over the same range
cubic_interp = interp1d(x_original, y_original, kind='cubic')
y_upsampled = cubic_interp(x_upsampled)

# Plotting the original data points and the interpolated signal
plt.figure(figsize=(8, 2.5))  # Adjusted height to make it half the original
plt.plot(x_original, y_original, 'o', label='Data points', color='blue')  # Original data points
plt.plot(x_upsampled, y_upsampled, '--', label='Cubic interpolation', color='orange')  # Cubic interpolation

# Adding titles and labels with white text
plt.title("Interpolation Visualization", color='white')
plt.xlabel("X-axis", color='white')
plt.ylabel("Y-axis", color='white')

# Adjust legend with smaller text
plt.legend(facecolor='black', edgecolor='white', labelcolor='white', fontsize=8)  # Smaller legend text size

# Display the plot with white grid
plt.grid(True, color='gray')
plt.gca().tick_params(colors='white')  # Set tick colors to white
plt.gcf().patch.set_facecolor('#042E60')  # Set figure background to a cyan-blue color

plt.show()

# %%


# Generate high-resolution data points (originally sampled at 100 points over the range 0-10)
x_high_res = np.linspace(0, 10, 100)
y_high_res = np.sin(x_high_res)

# Downsampling by selecting fewer points (10 points over the same range)
x_downsampled = np.linspace(0, 10, 10)
y_downsampled = np.sin(x_downsampled)

# Plotting the high-resolution signal and the downsampled signal
plt.figure(figsize=(8, 2.5))  # Adjusted height to make it shorter
plt.plot(x_high_res, y_high_res, '--', label='Original high-res signal', color='orange')  # High-resolution signal
plt.plot(x_downsampled, y_downsampled, 'o', label='Downsampled data points', color='blue')  # Downsampled points

# Adding titles and labels with white text
plt.title("Downsampling Visualization", color='white')
plt.xlabel("X-axis", color='white')
plt.ylabel("Y-axis", color='white')
plt.legend(facecolor='black', edgecolor='white', labelcolor='white', fontsize=8)  # Smaller legend text size

# Display the plot with white grid
plt.grid(True, color='gray')
plt.gca().tick_params(colors='white')  # Set tick colors to white
plt.gcf().patch.set_facecolor('#042E60')  # Set figure background to a cyan-blue color

plt.show()

# %%


# Generate time values for a 1-second signal sampled at 1000 Hz
fs = 1000  # Sampling frequency
t = np.linspace(0, 1, fs, endpoint=False)  # 1 second of data

# Generate a sine wave at 50 Hz with strong noise to simulate EMG-like artifacts
emg_signal = 5 * np.sin(2 * np.pi * 50 * t) + 3 * np.random.normal(0, 1, t.shape)

# Introduce large amplitude spikes (artifacts) into the signal
spike_indices = np.random.choice(np.arange(len(t)), size=10, replace=False)  # Randomly pick 10 points
emg_signal[spike_indices] += np.random.choice([30, -30, 40, -40, 50, -50], size=10)  # Add large spikes

 # Design a 20-400 Hz bandpass filter with a 6th order (more aggressive filtering)
lowcut = 20
highcut = 400
nyquist = 0.5 * fs
low = lowcut / nyquist
high = highcut / nyquist
b, a = butter(6, [low, high], btype='band')  # 6th-order filter

# Apply the filter to the EMG signal
filtered_signal = filtfilt(b, a, emg_signal)

# Plotting the original and filtered signals
plt.figure(figsize=(6, 3))  # Adjusted size to match the aspect ratio in your example
plt.plot(t, emg_signal, label='Original Signal', color='blue')  # Original noisy signal with artifacts
plt.plot(t, filtered_signal, label='Filtered Signal (20-500 Hz)', color='orange')  # Filtered signal

# Adding titles and labels
plt.title("EMG Signal Filtering", color='white')
plt.xlabel("Time (s)", color='white')
plt.ylabel("Amplitude", color='white')

# Configure legend and grid with white text on black background
plt.legend(facecolor='black', edgecolor='white', labelcolor='white', fontsize=8)
plt.grid(True, color='gray')
plt.gca().tick_params(colors='white')  # Set tick colors to white
plt.gcf().patch.set_facecolor('#042E60')  # Set figure background to cyan-blue

plt.show()

# %%


# Generate time values for a 1-second signal sampled at 1000 Hz
fs = 1000  # Sampling frequency
t = np.linspace(0, 1, fs, endpoint=False)  # 1 second of data

# Generate a sine wave at 50 Hz with strong noise to simulate EMG-like artifacts
emg_signal = 5 * np.sin(2 * np.pi * 50 * t) + 3 * np.random.normal(0, 1, t.shape)

# Introduce large amplitude spikes (artifacts) into the signal
spike_indices = np.random.choice(np.arange(len(t)), size=10, replace=False)  # Randomly pick 10 points
emg_signal[spike_indices] += np.random.choice([30, -30, 40, -40, 50, -50], size=10)  # Add large spikes

# Design a 20-400 Hz bandpass filter with a 6th order (more aggressive filtering)
lowcut = 20
highcut = 400  # Slightly reduced high cutoff frequency for more aggressive filtering
nyquist = 0.5 * fs
low = lowcut / nyquist
high = highcut / nyquist
b, a = butter(6, [low, high], btype='band')  # 6th-order filter

# Apply the filter to the EMG signal
filtered_signal = filtfilt(b, a, emg_signal)

# Rectify the signal (take the absolute value)
rectified_signal = np.abs(filtered_signal)

# Plotting the non-rectified and rectified signals on the same plot
plt.figure(figsize=(8, 3))

# Plot non-rectified signal
plt.plot(t, filtered_signal, label='Non-Rectified Signal', color='blue')

# Plot rectified signal
plt.plot(t, rectified_signal, label='Rectified Signal', color='orange', linestyle='--')

# Adding titles and labels
plt.title("Non-Rectified vs Rectified Signal", color='white')
plt.xlabel("Time (s)", color='white')
plt.ylabel("Amplitude", color='white')

# Configure legend and grid with white text on black background
plt.legend(facecolor='black', edgecolor='white', labelcolor='white', fontsize=8)
plt.grid(True, color='gray')
plt.gca().tick_params(colors='white')  # Set tick colors to white
plt.gcf().patch.set_facecolor('#042E60')  # Set figure background to cyan-blue

plt.show()

# %%


# Generate sample data between 0 and 0.1 (pre-normalized data)
t = np.linspace(0, 1, 100)  # Time vector from 0 to 1 second with 100 samples
pre_normalized_data = 0.1 * np.abs(np.sin(2 * np.pi * 5 * t))  # Sine wave data between 0 and 0.1

# Normalize the data to the range 0 to 2
normalized_data = (pre_normalized_data / np.max(pre_normalized_data)) * 2

# Plotting the pre-normalized and normalized data
plt.figure(figsize=(8, 3))

# Plot pre-normalized data
plt.plot(t, pre_normalized_data, label='Pre-normalized Data (0-0.1)', color='blue')

# Plot normalized data
plt.plot(t, normalized_data, label='Normalized Data (0-2)', color='orange', linestyle='--')

# Adding titles and labels
plt.title("Data Normalization", color='white')
plt.xlabel("Time (s)", color='white')
plt.ylabel("Amplitude", color='white')

# Configure legend and grid with white text on black background
plt.legend(facecolor='black', edgecolor='white', labelcolor='white', fontsize=8)
plt.grid(True, color='gray')
plt.gca().tick_params(colors='white')  # Set tick colors to white
plt.gcf().patch.set_facecolor('#042E60')  # Set figure background to cyan-blue

plt.show()


