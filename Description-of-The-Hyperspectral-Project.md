# Hyperspectral Anomaly Detection System Wiki

## Overview

This system implements a hyperspectral anomaly detection algorithm using SYCL for heterogeneous computing. The algorithm processes hyperspectral image data to identify anomalous pixels based on their spectral characteristics compared to the background.

## System Architecture

### Main Components

1. **Main Detector (Main_Detector_HW.cpp)**
   - Coordinates the overall detection process
   - Handles device selection (NVIDIA GPU → Intel CPU → host)
   - Manages the three-stage detection pipeline

2. **Transform Operations (LBL_FAD_Transform_Operations.cpp/h)**
   - Implements the core anomaly detection algorithms:
     - Stage 1: Background modeling
     - Stage 2: Background estimation
     - Stage 3: Anomaly detection

3. **Utilities (Utils.cpp/h)**
   - Provides helper functions for:
     - Endian conversion
     - Image format conversion (BIL/BIP/BSQ)

4. **Configuration (Configurations.h)**
   - Centralizes system parameters and constants

## Algorithm Description

### Three-Stage Detection Process

1. **Stage 1: Background Modeling**
   - Processes background blocks to identify representative pixels
   - Uses HyperLCA (Hyper Least Common Ancestor) operators
   - Outputs background indexes and blocks

2. **Stage 2: Background Estimation**
   - Estimates background characteristics from Stage 1 results
   - Computes Q and U matrices representing background properties
   - Determines detection threshold (tau)

3. **Stage 3: Anomaly Detection**
   - Processes all image blocks using background model
   - Identifies anomalous pixels based on spectral deviation
   - Outputs binary anomaly map

### Key Mathematical Operations

- **Centroid Calculation**: Average spectral signature computation
- **Brightness Calculation**: Pixel spectral energy measurement
- **Q/U Vector Computation**: Orthogonal basis vectors for background
- **Projection/Subtraction**: Removing background components from pixels

## Performance Optimization

### SYCL Implementation

The system leverages SYCL for heterogeneous computing:

1. **Device Selection Hierarchy**
   - Prefers NVIDIA GPUs when available
   - Falls back to Intel CPUs
   - Defaults to host execution if no accelerators available

2. **Parallelized Operations**
   - Centroid calculation
   - Image projection
   - Information subtraction

3. **Memory Management**
   - Uses USM (Unified Shared Memory) for device allocations
   - Explicit data transfers between host and device

## Configuration Parameters

Key parameters defined in Configurations.h:

```c
#define COLUMNS 1024        // Image width in pixels
#define LINES 825           // Image height in pixels
#define BANDS 160           // Number of spectral bands
#define BLOCK_SIZE 1024     // Processing block size
#define BLOCKS_BACKGROUND 100  // Number of background blocks
#define MAX_ENDMEMBERS_PER_BLOCK 8 // Max endmembers per block
#define MAX_NUMQU 32        // Maximum Q/U vectors
#define ALPHA 1             // Detection sensitivity parameter
```

## Build and Execution

### Build Requirements

- SYCL implementation (oneAPI, ComputeCpp, etc.)
- C++17 compatible compiler
- Intel Advisor (for annotation support)

### Execution

The program:
1. Reads input hyperspectral data from "mission.bin"
2. Processes the data through three detection stages
3. Writes anomaly map to "output/admap.txt"

## Verification and Debugging

The system includes verbose output options controlled by:

```c
#define VERBOSE         // Enables stage progress reporting
#define VERBOSE_DBG     // Enables detailed block-level debugging
#define BLOCK_DBG       // Specifies block for detailed debugging
```

Debug outputs are written to the "output" directory.

## Annotations

Intel Advisor annotations are used to mark:
- Key computational sites
- Task boundaries
- Iteration patterns

These help with performance analysis and optimization.

## File Formats

### Input
- Binary file containing unsigned short values
- Expected size: COLUMNS × LINES × BANDS × sizeof(unsigned short)

### Output
- Text file with one boolean value per line
- "true" indicates an anomalous pixel
- "false" indicates normal background pixel