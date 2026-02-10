import os
SOURCE_DIR = '/mnt/c/MYproj/Data/Newdataset/plastic'

if os.path.exists(SOURCE_DIR):
    files = os.listdir(SOURCE_DIR)
    print(f"✅ Folder found! Files inside: {files}")
else:
    print(f"❌ Path not found. Check if '/mnt/c/' is mounted correctly.")
    