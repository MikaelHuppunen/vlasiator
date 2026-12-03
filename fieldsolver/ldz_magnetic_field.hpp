/*
 * This file is part of Vlasiator.
 * Copyright 2010-2016 Finnish Meteorological Institute
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License along
 * with this program; if not, write to the Free Software Foundation, Inc.,
 * 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 */

#ifndef LDZ_MAGNETIC_FIELD_HPP
#define LDZ_MAGNETIC_FIELD_HPP

#include <vector>

#include "../definitions.h"
#include "../common.h"
//#include "../spatial_cells/spatial_cell_wrapper.hpp"
#include "../sysboundary/donotcompute.h"
#include "../sysboundary/outflow.h"
#include "../sysboundary/setmaxwellian.h"
#include "../sysboundary/copysphere.h"
#include "../sysboundary/ionosphere.h"

#include "fs_common.h"

#ifdef USE_GPU
void propagateMagneticFieldSimple(fsgrids::perbspan perb,
                                  fsgrids::perbspan perbdt2,
                                  fsgrids::bgbspan bgb,
                                  fsgrids::efieldspan e,
                                  fsgrids::efieldspan edt2,
                                  fsgrids::technicalspan technical, FieldSolverGrid &fsgrid,
                                  SysBoundaryDevice *sysBoundaries, creal& dt, cint& RKCase, const DeviceParameters& parameters);
#else
void propagateMagneticFieldSimple(fsgrids::perbspan perb,
                                  fsgrids::perbspan perbdt2,
                                  fsgrids::bgbspan bgb,
                                  fsgrids::efieldspan e,
                                  fsgrids::efieldspan edt2,
                                  fsgrids::technicalspan technical, FieldSolverGrid &fsgrid,
                                  SysBoundary& sysBoundaries, creal& dt, cint& RKCase);
#endif

#ifdef USE_GPU
__global__ void constructDoNotCompute(SBC::SysBoundaryConditionDevice* mem, const bool* periodic);
__global__ void constructMaxwellian(SBC::SysBoundaryConditionDevice* mem, const bool* periodic, const Real (*templateB)[3]);
__global__ void constructOutflow(SBC::SysBoundaryConditionDevice* mem, const bool* periodic);
__global__ void constructCopysphere(SBC::CopysphereDevice* mem, const bool* periodic, bool zeroPerB);
__global__ void constructIonosphere(SBC::IonosphereDevice* mem, const bool* periodic);
void uploadIndexToSysBoundary(SysBoundary& sysBoundaries, SysBoundaryDevice& host_sysBoundaries);
#endif

#endif
