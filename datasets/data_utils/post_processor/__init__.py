# -*- coding: utf-8 -*-
# Author: Runsheng Xu <rxx3386@ucla.edu>
# License: TDG-Attribution-NonCommercial-NoDistrib
#
# Release note: the import is done inside build_postprocessor so that importing this package never
# pulls in voxel_postprocessor, which needs the Cython extension utils/box_overlaps (built from
# utils/box_overlaps.pyx). STRAM itself does not use this processor.

__all__ = {
    'VoxelPostprocessor': None
    }


def build_postprocessor(anchor_cfg):
    process_method_name = anchor_cfg['core_method']
    assert process_method_name in ['VoxelPostprocessor']
    from datasets.data_utils.post_processor.voxel_postprocessor import VoxelPostprocessor

    anchor_generator = VoxelPostprocessor(
        anchor_params=anchor_cfg
    )

    return anchor_generator
