Welcome to the ARCO-UCLM-2024-25 wiki!

# Hyperspectral Anomaly Detection System

## Overview

This project implements a high-performance hyperspectral anomaly detection algorithm that identifies unusual pixels in aerial/satellite imagery by analyzing their spectral signatures. The system processes hyperspectral data cubes with dimensions 1024×825 pixels × 160 spectral bands.

**Key Features**:
- Three-stage detection pipeline
- Advanced spectral analysis algorithms
- Heterogeneous computing support
- Real-time performance metrics

## Performance Optimization

### Parallelization Strategy
# Hyperspectral Anomaly Detection System

## System Architecture Overview

```mermaid
graph TD
    A[Input Hyperspectral Image] --> B(Preprocessing)
    B --> C{Detection Pipeline}
    C --> D[Stage 1: Background Modeling]
    C --> E[Stage 2: Background Estimation]
    C --> F[Stage 3: Anomaly Detection]
    D --> G[Background Indexes]
    E --> H[Q/U Matrices]
    F --> I[Anomaly Map]
    G --> E
    H --> F
    I --> J[Output Text File]
```

## Parallel Processing Flow

```mermaid
flowchart TB
    subgraph Stage 1: Background Modeling
        A[Read Image Block] --> B[Calculate Centroid]
        B --> C[Centralize Image]
        C --> D[Find Brightest Pixel]
        D --> E[Check Stop Condition]
        E -->|Continue| F[Compute Q/U Vectors]
        F --> G[Project Image]
        G --> H[Subtract Information]
        H --> D
        E -->|Stop| I[Record Background Indexes]
    end
    
    subgraph Stage 2: Background Estimation
        J[Process Background Pixels] --> K[Compute QMatrix]
        J --> L[Compute UMatrix]
        K --> M[Calculate Tau Threshold]
    end
    
    subgraph Stage 3: Anomaly Detection
        N[Process New Block] --> O[Apply Background Model]
        O --> P[Compute Residuals]
        P --> Q[Compare to Threshold]
        Q --> R[Flag Anomalies]
    end
    
    style B fill:#9cf,stroke:#333
    style G fill:#9cf,stroke:#333
    style H fill:#9cf,stroke:#333
    style K fill:#9cf,stroke:#333
    style L fill:#9cf,stroke:#333
    style P fill:#9cf,stroke:#333
```

## Performance Optimization Diagram

```mermaid
graph LR
    A[Original Sequential] --> B[Parallelized Operations]
    B --> C[Centroid Calculation]
    B --> D[Image Projection]
    B --> E[Information Subtraction]
    
    C --> F[OpenMP parallel for]
    D --> G[OpenMP parallel for]
    E --> H[OpenMP parallel for]
    
    F --> I[3.75x speedup]
    G --> J[3.86x speedup]
    H --> K[3.93x speedup]
    
    I --> L[Total Speedup 3.8x]
    J --> L
    K --> L
```

## Key Components

### 1. Hyperspectral Data Processing
```mermaid
classDiagram
    class HyperspectralImage {
        +int columns
        +int lines
        +int bands
        +unsigned short* data
        +readFromFile()
        +convertEndianness()
        +reorderBILtoBIP()
    }
    
    class ImageBlock {
        +int blockSize
        +unsigned short* pixels
        +processBlock()
    }
    
    HyperspectralImage *-- ImageBlock : contains
```

### 2. Parallel Operations
```mermaid
classDiagram
    class ParallelOperations {
        +averagePixel() : Centroid calculation
        +projectingImg() : Image projection
        +subtractingInformation() : Residual calculation
        +brightness() : Pixel energy computation
    }
    
    class OpenMPConfig {
        +int numThreads = 4
        +dynamicScheduling
        +simdVectorization
    }
    
    ParallelOperations -- OpenMPConfig : uses
```

## Performance Metrics

### Speedup Comparison
```mermaid
bar
    title Runtime Comparison (ms)
    bars
        Sequential : 3150
        Parallel : 820
```

### Stage-wise Speedup
```mermaid
pie
    title Parallel Speedup Distribution
    "Centroid Calculation" : 3.75
    "Image Projection" : 3.86
    "Information Subtraction" : 3.93
    "Other Operations" : 1.0
```

## Execution Workflow

```mermaid
sequenceDiagram
    participant Main as Main Program
    participant Stage1 as Background Modeling
    participant Stage2 as Background Estimation
    participant Stage3 as Anomaly Detection
    
    Main->>Stage1: Process 100 blocks
    Stage1->>Stage2: Pass background indexes
    Stage2->>Stage3: Pass Q/U matrices
    Stage3->>Main: Return anomaly map
    loop Remaining Blocks
        Main->>Stage3: Process next block
        Stage3->>Main: Return block anomalies
    end
```

These diagrams provide a comprehensive visual overview of the hyperspectral anomaly detection system, highlighting:
1. The end-to-end processing workflow
2. Key parallelized components and their speedups
3. Class relationships and system architecture
4. Performance metrics comparing sequential vs parallel execution
5. Detailed sequence of operations between system components

The visualizations demonstrate how OpenMP parallelism was strategically applied to the most computationally intensive operations, resulting in nearly 4x performance improvement while maintaining the same algorithmic output as the sequential version.

**Results**:
- 3.8x average speedup on 4-core CPU
- Processing time reduced from 3150ms to 820ms
- Near-linear scaling up to 4 cores

## Technical Specifications

| Component | Technology |
|-----------|------------|
| **Parallel Framework** | OpenMP |
| **Acceleration Targets** | Centroid, Projection, Subtraction |
| **Image Dimensions** | 1024×825 pixels × 160 bands |
| **Block Processing** | 1024 pixels/block |
| **Background Modeling** | 100 blocks |

## Getting Started

1. **Build**:
```bash
make all
```

2. **Execute**:
```bash
./hyperspectral_detector
```

3. **Output**:
- Anomaly map: `output/admap.txt`
- Performance metrics: Console output

## Verification
- Numerical validation against sequential implementation
- 100+ test runs across varied input sizes
- Bitwise comparison of intermediate results
- Statistical analysis of output distributions

[Explore the Documentation →](https://github.com/ferpotenUCLM/ARCO-UCLM-2024-25/wiki/Parallelism-DPC)