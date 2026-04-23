import pandas as pd
import glob
import os

def merge_csvs_to_excel():
    # Find all CSV files in the current directory
    csv_files = glob.glob("*.csv")
    
    if not csv_files:
        print("No CSV files found in the current directory.")
        return

    output_file = "merged_experiment_data.xlsx"
    print(f"Found {len(csv_files)} CSV files. Merging into '{output_file}'...")

    # Create an Excel writer object
    # We use openpyxl as the engine which is standard for modern .xlsx files
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        for file in csv_files:
            try:
                # Read the CSV
                df = pd.read_csv(file)
                
                # Get the filename without the .csv extension to use as the sheet name
                # Excel restricts sheet names to 31 characters, so we truncate just in case
                sheet_name = os.path.splitext(file)[0][:31] 
                
                # Write to the Excel sheet
                df.to_excel(writer, sheet_name=sheet_name, index=False)
                print(f"  -> Added {file} as sheet '{sheet_name}'")
                
            except Exception as e:
                print(f"  -> Failed to process {file}. Error: {e}")

    print(f"\nSuccess! All files have been merged into '{output_file}'.")

if __name__ == "__main__":
    merge_csvs_to_excel()
