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
```mermaid
graph LR
A[Original Sequential] --> B[Parallelized Operations]
B --> C[Centroid Calculation]
B --> D[Image Projection]
B --> E[Information Subtraction]
C --> F[3.75x speedup]
D --> G[3.86x speedup]
E --> H[3.93x speedup]
```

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