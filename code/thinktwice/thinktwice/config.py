# Set the two weight paths from accuracy.csv.
NANO_WEIGHTS = r"C:\Development\programming\Python\python_projects\adaptive nureal network\runs\classify\cifar100_n\weights\best.pt"
SMALL_WEIGHTS = r"C:\Development\programming\Python\python_projects\adaptive nureal network\runs\classify\cifar100_s\weights\best.pt"
MEDIUM_WEIGHTS = r"C:\Development\programming\Python\python_projects\adaptive nureal network\runs\classify\cifar100_m\weights\best.pt"
DATA = r"C:\Development\programming\Python\python_projects\adaptive nureal network\data\cifar100_split"
DEVICE = "cpu"
IMGSZ = 224
WARMUP = 20
ACC_TOLERANCE = 0.003    # accuracy you accept losing to save time