import modal

# Start with base image and install apache-tvm-ffi
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu24.04", add_python="3.12")
    .pip_install("apache-tvm-ffi")
)

app = modal.App()

@app.function(image=image)
def check_tvm_ffi():
    import subprocess
    import os
    
    # Check Python site-packages locations
    result = subprocess.run(
        ["python3", "-c", "import site; print('\\n'.join(site.getsitepackages()))"],
        capture_output=True, text=True
    )
    print("Python site-packages locations:")
    print(result.stdout)
    
    # Check if tvm_ffi is installed using pip list
    result = subprocess.run(
        ["pip", "list"],
        capture_output=True, text=True
    )
    print("\nAll pip packages (checking for tvm):")
    for line in result.stdout.split('\n'):
        if 'tvm' in line.lower():
            print(line)
    
    # Try to import tvm_ffi
    print("\nTrying to import tvm_ffi:")
    try:
        import tvm_ffi
        print(f"tvm_ffi location: {tvm_ffi.__file__}")
        tvm_ffi_dir = os.path.dirname(tvm_ffi.__file__)
        print(f"tvm_ffi directory: {tvm_ffi_dir}")
        
        # List all contents recursively
        print(f"\nFull tvm_ffi directory structure:")
        for root, dirs, files in os.walk(tvm_ffi_dir):
            level = root.replace(tvm_ffi_dir, '').count(os.sep)
            indent = ' ' * 2 * level
            print(f"{indent}{os.path.basename(root)}/")
            sub_indent = ' ' * 2 * (level + 1)
            for file in files:
                print(f"{sub_indent}{file}")
            
        # Check for include directory specifically
        include_dir = os.path.join(tvm_ffi_dir, "include")
        print(f"\nInclude directory exists: {os.path.exists(include_dir)}")
        if os.path.exists(include_dir):
            print(f"Include directory contents:")
            for entry in os.listdir(include_dir):
                print(f"  {entry}")
                
        # Find all header files
        print(f"\nAll header files in tvm_ffi:")
        for root, dirs, files in os.walk(tvm_ffi_dir):
            for file in files:
                if file.endswith('.h'):
                    full_path = os.path.join(root, file)
                    rel_path = full_path.replace(tvm_ffi_dir, '')
                    print(f"  {rel_path}")
                    
        # Check the tvm-ffi-config command
        print("\ntvm-ffi-config output:")
        for flag in ["--includedir", "--dlpack-includedir", "--libfiles"]:
            result = subprocess.run(
                ["tvm-ffi-config", flag],
                capture_output=True, text=True
            )
            print(f"  {flag}: {result.stdout.strip()}")
                    
    except ImportError as e:
        print(f"tvm_ffi not installed: {e}")
    
    # Check pip show
    print("\nPip show apache-tvm-ffi:")
    result = subprocess.run(
        ["pip", "show", "apache-tvm-ffi"],
        capture_output=True, text=True
    )
    print(result.stdout)

@app.local_entrypoint()
def main():
    check_tvm_ffi.remote()
