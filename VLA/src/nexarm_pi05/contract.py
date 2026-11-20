"""Configurable OpenPI observation keys, RGB preprocessing and action mapping."""
import numpy as np
from PIL import Image
from .config import vector

def get_path(obj, keys):
    for key in keys:
        obj = obj[key]
    return obj

def set_path(obj, keys, value):
    for key in keys[:-1]:
        obj = obj.setdefault(key, {})
    obj[keys[-1]] = value

def resize_with_pad(rgb, shape):
    height, width = shape
    if rgb.shape[:2] == (height, width):
        return rgb.copy()
    h, w = rgb.shape[:2]
    ratio = max(w / width, h / height)
    new_h, new_w = max(1, int(h / ratio)), max(1, int(w / ratio))
    image = Image.fromarray(rgb).resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', (width, height), 0)
    canvas.paste(image, ((width - new_w) // 2, (height - new_h) // 2))
    return np.asarray(canvas).copy()

class Contract:
    def __init__(self, cfg):
        self.cfg, self.spec = cfg, cfg['contract']
    def observation(self, state, frames, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('task prompt cannot be empty')
        state = vector(state, 'robot feedback')[self.spec['state_indices']]
        state = state * np.asarray(self.spec['state_scale']) + np.asarray(self.spec['state_offset'])
        if not np.isfinite(state).all() or np.any(np.abs(state) > np.finfo(np.float32).max):
            raise ValueError('state mapping overflow')
        result = {}
        set_path(result, self.spec['state_path'], state.astype(np.float32))
        set_path(result, self.spec['prompt_path'], prompt)
        for camera in self.cfg['cameras']:
            rgb = np.asarray(frames[camera['name']].image)
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                raise ValueError('camera must supply uint8 HWC RGB')
            if camera.get('resize') is not None:
                rgb = resize_with_pad(rgb, camera['resize'])
            if camera.get('layout', 'HWC') == 'CHW':
                rgb = rgb.transpose(2, 0, 1)
            set_path(result, camera['observation_path'], np.ascontiguousarray(rgb))
        return result
    def actions(self, response, observed_state):
        try:
            raw = np.asarray(get_path(response, self.spec['action_path']))
        except (KeyError, TypeError) as exc:
            raise ValueError('policy response is missing configured action_path') from exc
        dim = self.spec['action_dim']
        if raw.ndim != 2 or raw.shape[1] != dim or not 1 <= raw.shape[0] <= 4096 or raw.dtype.kind not in 'iuf' or not np.isfinite(raw).all():
            raise ValueError(f'policy actions must be a finite [horizon, {dim}] numeric array')
        actions = raw[:, self.spec['action_indices']].astype(np.float64)
        actions = actions * np.asarray(self.spec['action_scale']) + np.asarray(self.spec['action_offset'])
        if self.spec['action_mode'] == 'delta':
            if self.spec.get('delta_reference', 'observation') == 'previous_target':
                actions = np.cumsum(actions, axis=0)
            actions += vector(observed_state, 'delta reference')
        if not np.isfinite(actions).all():
            raise ValueError('action mapping overflow')
        return actions
    def check_metadata(self, metadata, *, execute=False):
        if 'action_dim' in metadata and metadata['action_dim'] != self.spec['action_dim']:
            raise ValueError('server action_dim does not match configured action_dim')
        if 'state_key' in metadata and [metadata['state_key']] != self.spec['state_path']:
            raise ValueError('server state_key does not match configured state_path')
        if 'state_shape' in metadata and list(metadata['state_shape']) != [6]:
            raise ValueError('server state_shape does not match six-dimensional feedback')
        configured_keys=[c['observation_path'][0] for c in self.cfg['cameras']
                         if len(c['observation_path'])==1]
        image_keys=metadata.get('image_keys')
        if image_keys is not None:
            if (not isinstance(image_keys,list) or any(not isinstance(k,str) for k in image_keys)
                    or len(image_keys)!=len(set(image_keys)) or set(image_keys)!=set(configured_keys)
                    or len(configured_keys)!=len(self.cfg['cameras'])):
                raise ValueError('server image_keys do not match configured cameras')
        elif len(self.cfg['cameras'])>1 and self.cfg['robot']['backend']=='factory_deploy':
            raise ValueError('dual-camera deployment requires server image_keys for both views')
        if metadata.get('image_key') is not None:
            matched = [c for c in self.cfg['cameras'] if c['observation_path'] == [metadata['image_key']]]
            if len(matched) != 1:
                raise ValueError('server image_key does not match a configured camera')
            camera = matched[0]
            if metadata.get('image_format') == 'RGB uint8 HWC (480,640,3)':
                shape = camera.get('resize') or [camera['height'], camera['width']]
                if shape != [480, 640] or camera.get('layout', 'HWC') != 'HWC':
                    raise ValueError('server requires uint8 HWC RGB 480x640 without incompatible resizing')
        if image_keys and metadata.get('image_format')=='RGB uint8 HWC (480,640,3)':
            for camera in self.cfg['cameras']:
                shape=camera.get('resize') or [camera['height'],camera['width']]
                if shape!=[480,640] or camera.get('layout','HWC')!='HWC':
                    raise ValueError('server requires uint8 HWC RGB 480x640 for every camera')
        binary=self.cfg['control'].get('binary_gripper')
        feature_units=metadata.get('action_feature_units') or []
        action_names=metadata.get('action_names') or []
        score_advertised=(len(feature_units)==6 and feature_units[5]=='binary_open_closed'
                          or len(action_names)==6 and action_names[5]=='gripper_closed'
                          or 'binary gripper_closed' in str(metadata.get('action_units','')))
        if score_advertised and (not binary or binary.get('input_mode','servo_counts')!='binary_score'):
            raise ValueError('server gripper action is a binary score; configure binary_score threshold 0.5')
        if binary and binary.get('input_mode')=='binary_score':
            if (feature_units and (len(feature_units)!=6 or feature_units[5]!='binary_open_closed')
                    or action_names and (len(action_names)!=6 or action_names[5]!='gripper_closed')):
                raise ValueError('server gripper action metadata conflicts with configured binary score')
            if not score_advertised:
                # Some OpenPI servers omit action units entirely. A confirmed
                # local input mode can supply missing semantics, never override
                # an explicit server declaration of another action format.
                if metadata.get('action_units'):
                    raise ValueError('server action_units conflict with configured binary score gripper action')
                if not binary.get('input_mode_confirmed',False):
                    raise ValueError('server does not advertise the configured binary score gripper action; '
                                     'confirm the model semantics before setting binary_gripper.input_mode_confirmed=true')
        for key in ('state_units', 'action_units'):
            units = str(metadata.get(key, '')).lower()
            if 'absolute servo counts' in units:
                if self.cfg['control_mode'] != 'servo_counts':
                    raise ValueError('server uses absolute servo counts, not Cartesian pose units')
                if key == 'action_units' and self.spec['action_mode'] != 'absolute':
                    raise ValueError('server actions are absolute servo counts, not deltas')
        if execute and 'fps' in metadata and metadata['fps'] != self.cfg['control']['fps']:
            raise ValueError('server training fps differs from execution fps; do not silently resample the policy')
        advertised = metadata.get('nexarm_contract')
        if advertised is None:
            return
        expected = {'control_mode': self.cfg['control_mode'], 'action_dim': self.spec['action_dim'],
                    'action_mode': self.spec['action_mode']}
        if not isinstance(advertised, dict) or any(advertised.get(key) != value for key, value in expected.items()):
            raise ValueError('server nexarm_contract does not match local configuration')
