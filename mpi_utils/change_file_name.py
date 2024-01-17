import os

# Define the directory containing the files
directory = 'saved_csv/FetchSlide'

# Loop through all files in the directory
for filename in os.listdir(directory):
    # Check if the file name contains a certain string
    if '-obs' in filename:
        # Construct the new file name
        new_filename = filename.replace('-obs', '')
        # Rename the file
        os.rename(os.path.join(directory, filename), os.path.join(directory, new_filename))