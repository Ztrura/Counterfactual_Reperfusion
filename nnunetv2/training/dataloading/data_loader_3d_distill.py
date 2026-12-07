# Modified for Counterfactual_Reperfusion (nnU-Net v2 fork).
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from nnunetv2.training.dataloading.base_data_loader_distill import nnUNetDataLoaderBase_Distill
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDataset



class nnUNetDataLoader3D_Distill(nnUNetDataLoaderBase_Distill):
    def generate_train_batch(self):
        selected_keys = self.get_indices()
        # preallocate memory for data and seg
        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.int16)
        case_properties = []

        ''' qi modify '''
        data_after_all = np.zeros(self.data_shape, dtype=np.float32)
        case_info = []
        ''' ********* '''

        for j, i in enumerate(selected_keys):
            # oversampling foreground will improve stability of model training, especially if many patches are empty
            # (Lung for example)
            force_fg = self.get_do_oversample(j)

            # data, seg, properties = self._data.load_case(i)
            ''' qi modify '''
            data, data_after, seg, info, properties, properties_after = self._data.load_case(
                i,
                self.task_id,
                self.teacher_id,
                distill=True
            )
            # print('data: ', data.shape)
            # print('data_after: ', data_after.shape)
            # set_trace()
            case_info.append(info)
            ''' ********* '''
            case_properties.append(properties)

            # If we are doing the cascade then the segmentation from the previous stage will already have been loaded by
            # self._data.load_case(i) (see nnUNetDataset.load_case)
            shape = data.shape[1:]
            dim = len(shape)
            bbox_lbs, bbox_ubs = self.get_bbox(shape, force_fg, properties['class_locations'])

            # whoever wrote this knew what he was doing (hint: it was me). We first crop the data to the region of the
            # bbox that actually lies within the data. This will result in a smaller array which is then faster to pad.
            # valid_bbox is just the coord that lied within the data cube. It will be padded to match the patch size
            # later
            valid_bbox_lbs = np.clip(bbox_lbs, a_min=0, a_max=None)
            valid_bbox_ubs = np.minimum(shape, bbox_ubs)

            # At this point you might ask yourself why we would treat seg differently from seg_from_previous_stage.
            # Why not just concatenate them here and forget about the if statements? Well that's because segneeds to
            # be padded with -1 constant whereas seg_from_previous_stage needs to be padded with 0s (we could also
            # remove label -1 in the data augmentation but this way it is less error prone)
            this_slice = tuple([slice(0, data.shape[0])] + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)])
            data = data[this_slice]

            this_slice = tuple([slice(0, seg.shape[0])] + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)])
            seg = seg[this_slice]

            padding = [(-min(0, bbox_lbs[i]), max(bbox_ubs[i] - shape[i], 0)) for i in range(dim)]
            padding = ((0, 0), *padding)
            data_all[j] = np.pad(data, padding, 'constant', constant_values=0)
            seg_all[j] = np.pad(seg, padding, 'constant', constant_values=-1)

            ''' qi modify '''
            # shape_after = data_after.shape[1:]
            # bbox_lbs_after, bbox_ubs_after = self.get_bbox(shape_after, force_fg, properties_after['class_locations'])
            # valid_bbox_lbs_after = np.clip(bbox_lbs_after, a_min=0, a_max=None)
            # valid_bbox_ubs_after = np.minimum(shape_after, bbox_ubs_after)
            # this_slice_after = tuple([slice(0, data_after.shape[0])] + [slice(i, j) for i, j in zip(valid_bbox_lbs_after, valid_bbox_ubs_after)])
            # data_after = data_after[this_slice_after]
            # padding_after = [(-min(0, bbox_lbs_after[i]), max(bbox_ubs_after[i] - shape_after[i], 0)) for i in range(dim)]
            # padding_after = ((0, 0), *padding_after)
            # data_after_all[j] = np.pad(data_after, padding_after, 'constant', constant_values=0)

            data_after = data_after[this_slice]
            data_after_all[j] = np.pad(data_after, padding, 'constant', constant_values=0)
            # print(data_all[j].shape)
            # print(data_after_all[j].shape)
            # print('******************')
            # set_trace()
            ''' ********* '''

        if self.transforms is not None:
            if torch is not None:
                torch_nthreads = torch.get_num_threads()
                torch.set_num_threads(1)
            with threadpool_limits(limits=1, user_api=None):
                data_all = torch.from_numpy(data_all).float()
                ''' qi modify '''
                data_after_all = torch.from_numpy(data_after_all).float()
                ''' ********* '''
                seg_all = torch.from_numpy(seg_all).to(torch.int16)
                images = []
                images_after = []
                segs = []
                for b in range(self.batch_size):
                    # tmp = self.transforms(**{'image': data_all[b], 'segmentation': seg_all[b]})
                    # images.append(tmp['image'].unsqueeze(0))
                    ''' qi modify '''
                    tmp_data = torch.cat((data_all[b], data_after_all[b]), dim=0)
                    tmp = self.transforms(**{'image': tmp_data, 'segmentation': seg_all[b]})
                    images_after.append(tmp['image'][1].unsqueeze(0))
                    images.append(tmp['image'][0].unsqueeze(0))
                    ''' ********* '''
                    # print(tmp['image'].shape)
                    # print(tmp['image_after'].shape)
                    # print('******************')
                    # set_trace()
                    segs.append(tmp['segmentation'])
                data_all = torch.stack(images)
                seg_all = [torch.stack([s[i] for s in segs]) for i in range(len(segs[0]))]
                ''' qi modify '''
                data_after_all = torch.stack(images_after)
                del segs, images, images_after
                ''' ********* '''
                # del segs, images
            if torch is not None:
                torch.set_num_threads(torch_nthreads)
            ''' qi modify '''
            return {'data': data_all, 'data_after': data_after_all, 'target': seg_all, 'info': case_info, 'keys': selected_keys}
            ''' ********* '''
            # return {'data': data_all, 'target': seg_all, 'keys': selected_keys}

        ''' qi modify '''
        return {'data': data_all, 'data_after': data_after_all, 'target': seg_all, 'keys': selected_keys}
        ''' ********* '''
        # return {'data': data_all, 'target': seg_all, 'keys': selected_keys}


if __name__ == '__main__':
    folder = '/media/fabian/data/nnUNet_preprocessed/Dataset002_Heart/3d_fullres'
    ds = nnUNetDataset(folder, 0)  # this should not load the properties!
    dl = nnUNetDataLoader3D(ds, 5, (16, 16, 16), (16, 16, 16), 0.33, None, None)
    a = next(dl)