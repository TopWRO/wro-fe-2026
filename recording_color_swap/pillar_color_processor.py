#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reusable RGB pillar-color processing for recording, with standalone preview.

Derived from green_red_live_area_model_320x240.py. The exported area/aspect
models and reference palettes remain embedded, so the recorder needs only
this file, NumPy and OpenCV. Importing this module never opens hardware.
"""
import argparse

import base64

from itertools import combinations

from collections import deque

from dataclasses import dataclass, asdict

from datetime import datetime

import json

import os

from pathlib import Path

import signal

import sys

import time

import cv2

import numpy as np

# Ordinary color decisions act every frame. This only qualifies side-edge protection.
SWAP_CONFIRM_FRAMES = 5

@dataclass
class Settings:
    # Same red HSV defaults as Recording_N02.py, including the hue wraparound.
    hue_width: int = 10
    s_min: int = 100
    v_min: int = 70
    min_area: int = 30
    min_size: int = 5
    kernel: int = 3
    weak_s_min: int = 55
    weak_v_min: int = 10
    grow_pixels: int = 2

def seeded_red_mask(rgb, settings, history=None):
    """Strong red seeds select weak-red connected components; fill their holes.

    White/black alone are not positive evidence. Original green is excluded.
    History can seed a dark component, but cannot paint absent/gray background.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    strong = cv2.bitwise_or(
        cv2.inRange(hsv, (0,settings.s_min,settings.v_min), (settings.hue_width,255,255)),
        cv2.inRange(hsv, (180-settings.hue_width,settings.s_min,settings.v_min),(179,255,255)))
    weak = cv2.bitwise_or(
        cv2.inRange(hsv,(0,settings.weak_s_min,settings.weak_v_min),(15,255,255)),
        cv2.inRange(hsv,(165,settings.weak_s_min,settings.weak_v_min),(179,255,255)))
    c = rgb.astype(np.float32)
    weak[(c[:,:,0] <= c[:,:,1]*1.30) | (c[:,:,0] < c[:,:,2]*1.05)] = 0
    weak = cv2.morphologyEx(weak,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    strong = cv2.morphologyEx(strong,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    strong = cv2.morphologyEx(strong,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    selected = np.zeros(weak.shape,np.uint8)
    def grow_local(seed_image,pad,minimum):
        count,labels,stats,_=cv2.connectedComponentsWithStats(seed_image,8)
        for i in range(1,count):
            x,y,w,h,area=stats[i]
            if area<minimum or min(w,h)<settings.min_size:continue
            x0,y0=max(0,x-pad),max(0,y-pad)
            x1,y1=min(weak.shape[1],x+w+pad),min(weak.shape[0],y+h+pad)
            _,local_labels=cv2.connectedComponents(weak[y0:y1,x0:x1],8)
            hit=np.unique(local_labels[labels[y0:y1,x0:x1]==i])
            hit=hit[hit!=0]
            # Bounded growth cannot run along a dark track stripe/wood surface.
            local=np.isin(local_labels,hit).astype(np.uint8)*255
            selected[y0:y1,x0:x1] |= local
    grow_local(strong,settings.grow_pixels,settings.min_area)
    if history is not None:
        # History only retains inside its predicted footprint; it cannot expand
        # by another margin every frame and creep indefinitely into background.
        grow_local(history,0,settings.min_area)
    # Only close small gaps. Fill holes within each selected component, not hulls
    # spanning separate targets and not a whole bounding rectangle.
    selected = cv2.morphologyEx(selected,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours = cv2.findContours(selected,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
    filled = np.zeros(selected.shape,np.uint8)
    cv2.drawContours(filled,contours,-1,255,cv2.FILLED)
    return filled, weak, strong

def supported_edge_fragment(contour, bbox, shape, edge_history):
    """Current border pixels may extend an already locked target to its exit.

    History is only an association hint: an actual same-color contour must still
    exist now. Small interior noise and newly appearing border targets do not
    qualify for the reduced width/area thresholds.
    """
    if edge_history is None:
        return False
    x,y,w,h = bbox
    fh,fw = shape[:2]
    if not (x == 0 or x+w == fw):
        return False
    local = np.zeros((h,w),np.uint8)
    cv2.drawContours(local,[contour-np.int32([x,y])],-1,255,cv2.FILLED)
    overlap = (local != 0) & (edge_history[y:y+h,x:x+w] != 0)
    return bool(np.count_nonzero(overlap) >= max(1, .30*np.count_nonzero(local)))


def detect_red(rgb, settings, history=None, prepared=None, edge_history=None):
    """Return cleaned mask and up to twenty largest independent red regions.

    Do not swap RGB channels, resize the frame, or merge distant components.
    minAreaRect compensates for modest image-plane roll, NOT 3-D perspective.
    """
    mask, _, strong = prepared if prepared is not None else seeded_red_mask(rgb,settings,history)
    cores = cv2.findContours(strong,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
    core_info=[]
    for core in cores:
        moments=cv2.moments(core)
        if moments['m00']>=settings.min_area:
            center=(moments['m10']/moments['m00'],moments['m01']/moments['m00'])
            core_info.append((cv2.contourArea(core),core,center))

    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)[-2]
    frame_h, frame_w = mask.shape
    detections = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        foreground = contour
        area = float(cv2.contourArea(contour))
        x, y, w, h = cv2.boundingRect(contour)
        edge_fragment = supported_edge_fragment(contour,(x,y,w,h),rgb.shape,edge_history)
        if edge_fragment:
            # A final one-pixel-wide sliver has zero geometric contour area,
            # but still contains real pixels belonging to the locked target.
            area = max(area,float(cv2.countNonZero(mask[y:y+h,x:x+w])))
        if area < settings.min_area or (min(w, h) < settings.min_size and not edge_fragment):
            continue
        foreground_bbox=[int(x),int(y),int(w),int(h)]
        matches=[entry for entry in core_info if cv2.pointPolygonTest(foreground,entry[2],False)>=0]
        if matches:
            _,contour,_=max(matches,key=lambda entry:entry[0])
            area=float(cv2.contourArea(contour))
            x,y,w,h=cv2.boundingRect(contour)
        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect)
        edges = np.roll(box, -1, axis=0) - box
        lengths = np.linalg.norm(edges, axis=1)
        if min(lengths) < 1:
            if not edge_fragment:
                continue
            box = np.float32([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])
            edges = np.roll(box,-1,axis=0)-box
            lengths = np.linalg.norm(edges,axis=1)
        # Preserve screen-horizontal width and screen-vertical height. Sorting
        # edges into long/short would lose W/H>1 for the short, wide model.
        horizontal = int(np.argmax(np.abs(edges[:, 0]) / lengths))
        width = float(lengths[horizontal])
        height = float(lengths[(horizontal + 1) % 4])
        polygon = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        vertices = len(polygon)
        outline = "QUAD" if vertices == 4 and cv2.isContourConvex(polygon) else (
            "POLYGON-{}".format(vertices) if 3 <= vertices <= 6 else "IRREGULAR/ROUND")
        fx,fy,fw,fh=foreground_bbox
        clipped = fx<=0 or fy<=0 or fx+fw>=frame_w or fy+fh>=frame_h
        metrics = {
            "id": len(detections) + 1,
            "bbox_xywh": foreground_bbox,
            "shape_bbox_xywh": [int(x),int(y),int(w),int(h)],
            "shape_from_strong_core": bool(matches),
            "axis_width_px": int(w), "axis_height_px": int(h),
            "axis_w_over_h": float(w / h),
            "oriented_width_px": width, "oriented_height_px": height,
            "oriented_w_over_h": width / height,
            "oriented_h_over_w": height / width,
            "contour_area_px": area,
            "rectangle_fill": float(area / (width * height)),
            "polygon_vertices": vertices, "outline": outline,
            "touches_image_border": bool(clipped),
        }
        detections.append({"metrics": metrics, "contour": contour,
                           "foreground_contour": foreground,"box":box,"polygon":polygon})
        if len(detections) == 20:
            break
    return mask, detections

@dataclass
class Rules:
    model_margin: float = 0.15  # SVM decision margin; not a probability.
    edge_pixels: int = 1
    edge_s_min: int = 40
    edge_v_min: int = 15
    switch_frames: int = 5
    straight_edges: bool = True
    confirm_frames: int = SWAP_CONFIRM_FRAMES
    lock_on_confirm: bool = True
    max_missed_frames: int = 6
    border_margin: int = 3
    border_fill_pixels: int = 4

def ordered_corners(box):
    top, bottom = np.array_split(box[np.argsort(box[:, 1])], 2)
    top, bottom = top[np.argsort(top[:, 0])], bottom[np.argsort(bottom[:, 0])]
    return np.float32([top[0], top[1], bottom[1], bottom[0]])

def average_edge_geometry(detection):
    """Approximate the actual silhouette with a maximum-area inscribed quad.

    Do NOT measure minAreaRect edges: opposite rectangle edges are already equal.
    A multi-face 5/6-corner silhouette has no unique true 4-corner interpretation;
    this is an explicit approximation, with fit quality reported for inspection.
    """
    hull = cv2.convexHull(detection['contour'])
    perimeter = cv2.arcLength(hull, True)
    points = cv2.approxPolyDP(hull, .015 * perimeter, True).reshape(-1,2)
    epsilon = .015
    while len(points) > 12 and epsilon < .10:
        epsilon += .005
        points = cv2.approxPolyDP(hull, epsilon*perimeter, True).reshape(-1,2)
    if len(points) < 4 or len(points) > 12:
        return {'average_quad_valid': False, 'average_w_over_h': None,
                'average_quad_points': [], 'quad_fit_fraction': 0.0}
    quad = max((points[list(ids)].astype(np.float32) for ids in combinations(range(len(points)),4)),
               key=cv2.contourArea)
    # Order top/bottom in the upright box coordinate system, compensating roll.
    matrix = cv2.getPerspectiveTransform(ordered_corners(detection['box']),
                                         np.float32([[0,0],[1,0],[1,1],[0,1]]))
    local = cv2.perspectiveTransform(quad.reshape(-1,1,2), matrix).reshape(-1,2)
    indices = np.argsort(local[:,1])
    upper, lower = indices[:2], indices[2:]
    upper = upper[np.argsort(local[upper,0])]
    lower = lower[np.argsort(local[lower,0])]
    quad = quad[[upper[0],upper[1],lower[1],lower[0]]]
    tl,tr,br,bl = quad
    top, bottom = float(np.linalg.norm(tr-tl)), float(np.linalg.norm(br-bl))
    left, right = float(np.linalg.norm(bl-tl)), float(np.linalg.norm(br-tr))
    width, height = (top+bottom)/2.0, (left+right)/2.0
    fit = float(cv2.contourArea(quad) / max(cv2.contourArea(hull),1.0))
    valid = bool(cv2.isContourConvex(quad) and min(top,bottom,left,right)>3 and fit >= .75)
    return {'average_quad_valid': valid, 'average_quad_points': quad.astype(int).tolist(),
            'edge_top_width_px': top, 'edge_bottom_width_px': bottom,
            'edge_left_height_px': left, 'edge_right_height_px': right,
            'average_width_px': width, 'average_height_px': height,
            'average_w_over_h': width/height if height else None,
            'average_h_over_w': height/width if width else None,
            'quad_fit_fraction': fit}

class Stabilizer:
    """Classify every frame immediately and qualify left/right edge protection.

    Raw classification always controls an ordinary in-frame target: TEXTURE
    changes color immediately; NORMAL/UNKNOWN keep its current pixels. A run of
    complete-view TEXTURE frames qualifies protection only at the horizontal
    image borders. Tall and short both vote for the same swap action. Interior
    KEEP/UNKNOWN evidence or any missed frame revokes that qualification. Top or
    bottom clipping alone never activates historical color protection.

    ``swap_locked`` is retained as a compatibility key, but means only that edge
    protection is ready, not that the target's interior classification is locked.
    Unmatched tracks never render historical masks, and expire after
    max_missed_frames empty updates.
    Crossing, merged targets and same-place replacements remain ambiguous for a
    geometry-only tracker; uncertain reacquisition is deliberately conservative.

    Rules(confirm_frames=1, lock_on_confirm=False) selects the original state,
    association and mask rules for algorithm-equivalence checks.
    """
    def __init__(self, rules):
        if rules.confirm_frames < 1:
            raise ValueError('confirm_frames must be at least 1')
        if rules.max_missed_frames < 0 or rules.border_margin < 0:
            raise ValueError('max_missed_frames and border_margin must be nonnegative')
        self.rules = rules
        self.legacy_mode = rules.confirm_frames == 1 and not rules.lock_on_confirm
        self.reset()

    def reset(self):
        self.tracks, self.next_id = {}, 1
        self.last_mask = None

    def hint(self, shape, locked_only=False):
        hint = np.zeros(shape[:2],np.uint8)
        for t in self.tracks.values():
            if locked_only and not t.get('swap_locked', False):
                continue
            if t['missed'] <= min(3, self.rules.max_missed_frames):
                steps = 1 if self.legacy_mode else t['missed'] + 1
                dx,dy = t['velocity'] * steps
                matrix = np.float32([[1,0,dx],[0,1,dy]])
                predicted = cv2.warpAffine(t['active'].astype(np.uint8)*255,
                                          matrix,(shape[1],shape[0]))
                hint = cv2.bitwise_or(hint,predicted)
        return hint

    @staticmethod
    def association(a,b):
        ax,ay,aw,ah = a; bx,by,bw,bh = b
        inter = max(0,min(ax+aw,bx+bw)-max(ax,bx))*max(0,min(ay+ah,by+bh)-max(ay,by))
        iou = inter/max(aw*ah+bw*bh-inter,1)
        distance = np.hypot(ax+aw/2-bx-bw/2,ay+ah/2-by-bh/2)
        scale = max(np.hypot(aw,ah),np.hypot(bw,bh),1)
        area_change = aw*ah/max(bw*bh,1)
        if not .25 <= area_change <= 4 or (iou < .08 and distance > .35*scale):
            return None
        return float(iou - .25*distance/scale)

    @staticmethod
    def clipped_box(bbox, width, height):
        x,y,w,h = bbox
        left,top = max(0., x),max(0., y)
        right,bottom = min(float(width), x+w),min(float(height), y+h)
        if right <= left or bottom <= top:
            return None
        return [left,top,right-left,bottom-top]

    def border_axes(self, bbox, width, height):
        x,y,w,h = bbox
        margin = self.rules.border_margin
        return (x <= margin or x+w >= width-margin,
                y <= margin or y+h >= height-margin)

    def current_association(self, bbox, predicted, track, width, height):
        """Bounded matching permits an existing target to narrow at the border."""
        clipped = self.clipped_box(predicted, width, height)
        if clipped is None:
            return None
        ax,ay,aw,ah = bbox
        bx,by,bw,bh = clipped
        ix = max(0., min(ax+aw,bx+bw)-max(ax,bx))
        iy = max(0., min(ay+ah,by+bh)-max(ay,by))
        inter = ix * iy
        small_overlap = inter / max(min(aw*ah,bw*bh), 1.)
        # A nearby newly appearing object must not inherit a former target's lock
        # simply because its center is close. After a gap demand real overlap.
        if track['swap_locked'] and (small_overlap < .15 or
                (track['missed'] > 0 and small_overlap < .50)):
            return None
        margin = self.rules.border_margin
        same_x_edge = ((ax <= margin and bx <= margin) or
                       (ax+aw >= width-margin and bx+bw >= width-margin))
        same_y_edge = ((ay <= margin and by <= margin) or
                       (ay+ah >= height-margin and by+bh >= height-margin))
        old_x_edge,old_y_edge = self.border_axes(track['bbox'], width, height)
        if track['swap_locked'] and track['missed'] > 0:
            if (old_x_edge and not same_x_edge) or (old_y_edge and not same_y_edge):
                return None
        score = self.association(bbox, clipped)
        if score is not None:
            return score
        # Only relax the clipped dimension. The other dimension and the actual
        # observed overlap still have to describe the same visible target.
        side_continuation = same_x_edge and min(ah,bh)/max(ah,bh,1.) >= .50 and iy/max(min(ah,bh),1.) >= .75
        end_continuation = same_y_edge and min(aw,bw)/max(aw,bw,1.) >= .50 and ix/max(min(aw,bw),1.) >= .75
        if (side_continuation or end_continuation) and small_overlap >= .70 and aw*ah <= 4*bw*bh:
            return float(.08 + .30*small_overlap)
        return None

    def update_decision(self, track, raw, partial, horizontal_border=False):
        track['edge_protection_active'] = False
        if self.legacy_mode:
            proposal = track['state']
            if raw != 'UNKNOWN-KEEP' and not (partial and track['state'] != 'UNKNOWN-KEEP'):
                proposal = raw
            if proposal != track['state']:
                track['votes'] = track['votes']+1 if track['pending'] == proposal else 1
                track['pending'] = proposal
                if track['votes'] >= self.rules.switch_frames:
                    track['state'] = proposal
                    track['pending'],track['votes'] = None,0
            else:
                track['pending'],track['votes'] = None,0
            return
        # Every ordinary observation acts immediately, including the first frame
        # after a hand/occlusion moves away. Confirmation gates edge protection,
        # never the ordinary classifier or its current-color rendering.
        track['state'] = raw
        if horizontal_border and track['swap_locked']:
            track['state'] = track['confirmed_decision']
            track['edge_protection_active'] = True
            return
        if partial or horizontal_border:
            # Partial frames cannot create qualification. Existing complete-view
            # evidence remains available, but only a side edge can activate it.
            # In particular top-only clipping still uses this frame's raw class.
            if not track['swap_locked']:
                track['confirmation_votes'] = 0
                track['votes'],track['pending'] = 0,None
            return
        if raw.endswith('TEXTURE'):
            track['confirmation_votes'] += 1
            track['votes'] = track['confirmation_votes']
            track['pending'] = 'SWAP'
            if track['confirmation_votes'] >= self.rules.confirm_frames:
                track['confirmation_votes'] = self.rules.confirm_frames
                track['confirmed_decision'] = raw
                track['swap_locked'] = bool(self.rules.lock_on_confirm)
                track['pending'],track['votes'] = None,0
        else:
            track['confirmation_votes'] = 0
            track['votes'],track['pending'] = 0,None
            track['swap_locked'] = False
            track['confirmed_decision'] = None

    def update(self,detections,rgb,settings,weak=None):
        fh,fw = rgb.shape[:2]
        if weak is None:_,weak,_ = seeded_red_mask(rgb,settings)
        pairs=[]
        for i,d in enumerate(detections):
            for tid,t in self.tracks.items():
                if t['missed'] > self.rules.max_missed_frames:
                    continue
                if t.get('source_color') != d['metrics'].get('source_color'):
                    continue
                predicted = list(t['bbox'])
                predicted[0] += t['velocity'][0]*(t['missed']+1)
                predicted[1] += t['velocity'][1]*(t['missed']+1)
                score = (self.association(d['metrics']['bbox_xywh'],predicted) if self.legacy_mode else
                         self.current_association(d['metrics']['bbox_xywh'],predicted,t,fw,fh))
                if score is not None:pairs.append((score,i,tid))
        assigned,used = {},set()
        for _,i,tid in sorted(pairs,reverse=True):
            if i not in assigned and tid not in used:assigned[i]=tid;used.add(tid)
        for t in self.tracks.values():t['missed']+=1
        self.last_mask = np.zeros((fh,fw),np.uint8)
        for i,d in enumerate(detections):
            m=d['metrics']; raw=m['decision']; ratio=m['classification_ratio']
            current=np.zeros((fh,fw),np.uint8)
            cv2.drawContours(current,[d['foreground_contour']],-1,255,cv2.FILLED)
            bbox=m['bbox_xywh']; center=np.array([bbox[0]+bbox[2]/2,bbox[1]+bbox[3]/2])
            border_x,border_y = self.border_axes(bbox,fw,fh)
            if not self.legacy_mode:
                m['partial_view'] = bool(m['partial_view'] or border_x or border_y)
            if i not in assigned:
                tid=self.next_id;self.next_id+=1
                t={'bbox':bbox,'center':center,'velocity':np.zeros(2),'missed':0,
                   'prob':current.astype(np.float32)/255,'active':current!=0,'box':ordered_corners(d['box']),
                   'ratios':deque(maxlen=7),'state':raw,
                   'pending':None,'votes':0,'source_color':m.get('source_color'),
                   'confirmation_votes':0,'swap_locked':False,'confirmed_decision':None,
                   'edge_protection_active':False}
                self.tracks[tid]=t
                previous_active=current!=0
            else:
                tid=assigned[i];t=self.tracks[tid]
                elapsed = t['missed']
                delta=center-t['center']
                # A one-pixel contour protrusion must not move the whole history
                # mask. Small real motion is absorbed by the current-mask update.
                delta[np.abs(delta)<2.0]=0
                matrix=np.float32([[1,0,delta[0]],[0,1,delta[1]]])
                previous=cv2.warpAffine(t['prob'],matrix,(fw,fh))
                previous_active=cv2.warpAffine(t['active'].astype(np.uint8),matrix,(fw,fh),
                                               flags=cv2.INTER_NEAREST)!=0
                t['prob']=.65*previous+.35*(current.astype(np.float32)/255)
                observed_velocity = delta if self.legacy_mode else delta/max(elapsed,1)
                t['velocity']=.5*t['velocity']+.5*observed_velocity
                if not self.legacy_mode:
                    # A clipped bbox's center changes when its visible width or
                    # height shrinks. It is not evidence of accelerating motion
                    # out of view; retain the current sliver until actual loss.
                    if border_x:t['velocity'][0]=0.
                    if border_y:t['velocity'][1]=0.
                shifted=t['box']+delta
                t['box']=.65*shifted+.35*ordered_corners(d['box'])
                t['center'],t['bbox'],t['missed']=center,bbox,0
            if ratio is not None and raw!='UNKNOWN-KEEP' and not m['partial_view']:
                t['ratios'].append(float(ratio))
            measured=float(np.median(t['ratios'])) if t['ratios'] else ratio
            self.update_decision(t,raw,m['partial_view'],horizontal_border=border_x)
            # Keep moving mask memory only where the CURRENT image supports it.
            # Interior holes are already filled. Strong core comes in immediately.
            near=cv2.dilate(current,np.ones((2*self.rules.edge_pixels+1,2*self.rules.edge_pixels+1),np.uint8))
            allowed=(current!=0)|((near!=0)&(weak!=0))
            stable=((t['prob']>=.55)|(previous_active&(t['prob']>=.25))) & allowed
            if not self.legacy_mode and t['state'].endswith('TEXTURE'):
                # Current reliable foreground enters immediately; its leading
                # edge must not wait for confirmation or the history EMA.
                stable |= current != 0
            t['prob'][~allowed]=0
            t['active']=stable
            d['render_mask']=stable.astype(np.uint8)*255
            d['warp_box']=t['box'].astype(np.float32)
            self.last_mask=cv2.bitwise_or(self.last_mask,d['render_mask'])
            m['raw_decision']=raw;m['decision']=t['state'];m['track_id']=tid
            m['filtered_ratio']=measured;m['pending_votes']=t['votes']
            m['decision_held']=bool(t['state']!=raw)
            m['swap_locked']=t['swap_locked']
            m['edge_protection_ready']=t['swap_locked']
            m['edge_protection_active']=t['edge_protection_active']
            m['confirmation_votes']=t['confirmation_votes']
            m['confirm_frames_required']=self.rules.confirm_frames
            m['near_image_border']=bool(border_x or border_y)
        for tid,t in self.tracks.items():
            if tid not in used and t['missed'] > 0:
                # A missed frame interrupts qualification, including a previous
                # ready state, so a replacement cannot inherit edge protection.
                t['confirmation_votes']=0
                if not self.legacy_mode:
                    t['votes'],t['pending']=0,None
                    t['swap_locked']=False
                    t['confirmed_decision']=None
                    t['edge_protection_active']=False
        self.tracks={tid:t for tid,t in self.tracks.items() if t['missed']<=self.rules.max_missed_frames}

def write_png(path, pixels):
    ok, encoded = cv2.imencode('.png', pixels)
    if not ok:
        raise OSError('Could not encode PNG')
    encoded.tofile(str(path))

def configure_camera(cam):
    # Exact Recording_N02.py settings/order. No added Picamera2 controls.
    camera = cam.camera
    camera.framerate = 30
    camera.exposure_mode = 'off'
    camera.awb_mode = 'off'
    camera.iso = 100
    camera.shutter_speed = 15000
    camera.exposure_compensation = 0
    camera.awb_gains = (1.2, 1.5)

def read_rgb(path):
    bgr = cv2.imdecode(np.fromfile(str(Path(path).expanduser()), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError('Cannot read image: {}'.format(path))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

MODELS = json.loads('{"red":{"features":["log_area","box_ratio"],"classes":["low","stand","tall"],"mean":[-4.837433045306314,0.5948189059163278],"scale":[1.1339165055692488,0.2404555357615332],"support_vectors":[[1.2217420437482722,3.0251055216280665],[-0.3950445451767408,0.298798423678601],[1.3271841259046782,1.4661731690703308],[-0.1666353782046979,0.29225961686998825],[1.5225579415619979,2.8734924110068203],[1.543944534763467,3.066652012071268],[0.21397135076710616,2.5317559137395835],[-1.610841174096772,0.16016883017231967],[1.6856207124182547,0.37974797889472184],[0.008903119345635065,-0.6997528049999734],[0.6358234264070907,-0.5536948811141721],[1.8488343065148423,1.0946408234959961],[0.7210292820928705,-0.49611771296460355],[1.7420416813380184,0.44650750077762275],[-0.12895628591130845,-0.7565994650102075],[1.6018665879249836,0.2744782057706092],[-0.4732236812339517,-0.8282602889910096],[-0.9471498023471907,-1.0271870771349432],[-0.9906018984801839,-0.9374181931132696],[-0.7368953239318589,-0.8800243286064937],[0.003148455221007116,-0.7372174110002069],[0.44639859594577797,-0.5676125199228153],[0.5984126332176433,-0.643856090351202],[0.025945179084152854,-0.7273294945499797],[-0.4203419527530229,-0.9488333821348427],[-0.04125181770244689,-0.6913842367606863],[-0.31698780566262935,-0.8515013948262478],[-0.6095820052244801,-0.9151708759674129],[0.5493006345942242,-0.432136939458062],[1.3329544789745904,0.11909864466067635],[1.9068737940181906,3.439827886785955],[1.6971128040872963,0.504233897802422],[-0.14588385259004774,-0.7195419467110392],[0.3087051764881719,-0.6428713622808608],[0.04953790865466286,-0.6990829183751248],[-0.7105680211692149,-0.8894210117843825],[-0.34438472547313587,-0.8016323922410763],[1.2170172482219024,-0.10381713510485095],[0.7003234353505211,-0.35827196452980953],[-0.2863986416302411,-0.7860991918414805],[-0.5952418657239821,-0.892896275982107],[-0.5508602171278606,-0.8328391375123607],[-0.2188980128393143,-0.8216006397793642],[-0.06587887407592428,-0.76755353157248],[-0.07371802922851936,-0.7125285894579455],[-0.07529425690076606,-0.7171490971833816],[0.0074679698867616525,-0.2025610937056532],[0.15158289652290344,0.47427476471102087],[1.26661500788644,-1.2439624483928293],[1.6419284096586733,0.19098948073202385],[-0.9387105116506094,-0.39433030982643913],[-1.0504927328429114,-0.9761524329637764],[-0.42972394706460143,-1.0548406016680743],[2.5814235386142337,0.5631076411813123],[-0.4831887493835339,-1.1491435527241372],[-0.45848407660552304,-1.0858240280979774],[-0.45848407660552304,-1.0992076062325375],[-0.498350712769667,-1.1830628782180121],[-0.4757044118369543,-1.1464506482999512],[-0.4732236812339517,-1.1741002552601314],[-0.46092363320365315,-1.0441385976878494],[-0.5034631859154878,-1.2051608547897636],[0.4559515112408266,1.7809061954896463],[1.1967428116899486,-0.6351809165505994],[0.8548708454049997,-0.7708178645550591],[0.017465314250882706,-0.9998669750523677],[2.4735468229349187,0.5642521290045777],[1.7747814111360138,-0.0069272593288880364],[-0.01581784883695067,-0.8656581131437],[0.6042724497791212,-0.48587509059318695],[0.07650940366498289,-0.4327718111128559],[-0.6300581954800856,-0.831399941780629],[-0.4110587181098304,-0.8367520569595986],[0.44988436786673525,-0.43857139906520126],[1.2041693747173388,-0.161288861123999],[1.2235525538234067,-0.31687666804091036],[0.5046783326797046,-0.5489223225437018],[0.1661000827294909,-0.8377620438487424],[-0.3337464885394394,-0.89402704208941],[0.02453751853332561,-0.6180256717295948],[0.5662311556545342,-0.18443216908815713],[1.8413256935080564,0.548779079216805],[0.6386365042240493,-0.5768888446853754],[-0.18252588285312607,-0.6693807413311843],[-0.9179589860359599,-0.11969486766756679],[0.10396882297219183,-0.4587264007205216],[1.0418257501440202,-0.4041507689996036],[1.5307664862024277,-0.14018302674642663],[-0.4781921402788511,-1.0874591502119435],[-0.16488731192798703,-1.023590476460728],[-0.6330225651547446,-1.0247315108135355],[-0.9513999269483223,-0.648949909805616]],"dual_coef":[[0.0,7.793790737518756,6.98546922155536,10.0,0.3315799712959422,10.0,0.0,4.465782203633159,-0.0,-0.0,-0.0,-7.06421630667722,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-10.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-2.5124058273259986,-10.0,-0.0,-0.0,-10.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-10.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-4.611874337122392,-5.5988436339718755,-0.0,-0.0,-10.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-2.872712473331157],[0.26411959492076004,5.164831584215049,10.0,10.0,0.0,0.0,2.292517538133779,5.3619617271558315,10.0,10.0,10.0,0.0,10.0,10.0,10.0,10.0,10.0,10.0,7.718730775246037,9.5293195490591,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,0.9243392724326214,4.144746414075807,4.098497981696787,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,6.680369373367269,10.0,10.0,10.0,10.0,0.0,0.0,10.0,10.0,0.0,10.0,-10.0,-0.025228626519774068,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-0.44428251675488734,-7.925003836135329,-4.701488386467629,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0]],"intercept":[-1.007260917332027,-0.39727682193891567,-1.7111056010916985],"n_support":[8,44,40],"gamma":0.2,"area_range":[0.0008984375,0.19326822916666667],"training_samples":365,"selection":{"scope":"pooled","C":10,"gamma":0.2,"stand_weight":1.0,"bottom_row_training_jitter_px":0,"grouped":{"n":114,"correct_height":114,"correct_action":114,"standard":48,"standard_swapped":0,"special":66,"special_missed":0},"grouped_new":{"n":30,"correct_height":30,"correct_action":30,"standard":14,"standard_swapped":0,"special":16,"special_missed":0}},"default_margin":0.15,"calibration_date":"2026-11-27","parking_board":{"blue_red_percent":37,"red_core_blue_percent":34,"blue_green_excess_percent":10,"calibration_date":"2026-11-29"}},"green":{"features":["log_area","full_box_ratio","bottom_y"],"classes":["low","stand","tall"],"mean":[-4.87667714152643,0.6017369889198465,0.2845212765957449],"scale":[1.126852174594209,0.24379571223240906,0.15528717880218038],"support_vectors":[[0.03654088840255443,0.608144457187234,0.5558221702742182],[0.5828668580924115,1.1065458457015878,1.5486064288063335],[0.9212071854815455,1.1657405577669724,2.2462386104775494],[1.0929696180921549,2.845486931798659,2.0852465685534223],[-0.9398542439241694,0.18590095466196568,-0.43696208825789723],[1.5884499566382115,2.1149255250209875,3.5341749458705642],[-0.6801963279605457,0.03845118805403536,-0.35646606729583397],[-1.642180085623632,0.14203136014784518,-1.05409824896705],[-0.6966611387973607,1.6335931728794788,-0.22230603235906155],[1.4355180154097194,2.379374812703373,3.480510931895855],[0.39052355445523823,2.5585072789005183,1.011966289059244],[0.03654088840255443,0.608144457187234,0.7704782261730538],[0.9212071854815455,1.1657405577669724,2.4608946663763853],[-0.06182159775262011,0.6277409900941467,0.7168142121983447],[1.0929696180921549,2.845486931798659,2.2999026244522582],[1.5669292890867876,2.066767156643391,3.5341749458705642],[1.5884499566382115,2.1149255250209875,3.7488310017694],[-0.6801963279605457,0.03845118805403536,-0.14181001139699806],[-1.642180085623632,0.14203136014784518,-0.8394421930682143],[-1.7886764531874562,1.177838215292484,-0.8662742000555689],[0.6668044172394278,1.453491319590287,0.9851342820718896],[1.4355180154097194,2.379374812703373,3.0511988200981834],[0.39052355445523823,2.5585072789005183,0.5826541772615725],[0.03654088840255443,0.608144457187234,0.34116611437538247],[0.5828668580924115,1.1065458457015878,1.333950372907498],[0.9212071854815455,1.1657405577669724,2.031582554578714],[0.6458206368390726,2.5711462284870112,0.8778062541224717],[0.8079838886801025,2.6706764895644897,1.2266223449580798],[0.059517650143344196,1.949116080310347,0.12651005847654673],[1.0929696180921549,2.845486931798659,1.8705905126545868],[-0.9398542439241694,0.18590095466196568,-0.6516181441567329],[1.5669292890867876,2.066767156643391,3.1048628340728928],[-0.15966627406052908,0.5727837098268336,-0.1149780044096437],[-0.6801963279605457,0.03845118805403536,-0.5711221231946697],[-0.9985859111059218,0.3134771856958233,-0.8931062070429232],[0.5159518225809627,1.2580763285650922,0.5558221702742182],[-0.8644612825478831,1.6335931728794788,-0.9199382140302778],[-0.45391628616030605,0.38382828408763253,-0.3564660672958338],[0.24555285835525414,2.366056680937383,0.20700607943860985],[-0.6769397083508933,1.6335931728794788,-0.7589461721061508],[-1.642180085623632,0.14203136014784518,-1.2687543048658858],[-1.7886764531874562,1.177838215292484,-1.2955863118532402],[-0.7986958043205294,-0.5159540031607983,-0.8662742000555689],[1.6467351280183482,0.245486110910452,1.8705905126545868],[-0.4413640564135262,-0.8701005684515511,-0.5174581092199607],[-0.7066886787965648,-0.8214963798060234,-0.8394421930682143],[-0.3764893017857146,-0.8477397542946444,-0.5711221231946697],[0.03799449699573856,-0.786854910333341,-0.2491380393464161],[0.48402341010024974,-0.6634119600505908,0.28750210040067337],[1.1944407657860494,-0.05368728252131483,1.3339503729074975],[0.6369904361459329,-0.6139343450781181,0.5289901632868634],[0.060934135436454186,-0.7627186386575331,-0.08814599742228932],[-0.3881508079329523,-0.8078406128384907,-0.46379409524525184],[0.8766200373492135,-0.18365874314931652,0.6363181912362816],[0.3130409405160333,-0.5530580581277154,0.1265100584765464],[-0.28414872500931393,-0.852343059430231,-0.35646606729583397],[-0.5785772221957188,-0.9266313607805068,-0.5711221231946697],[-0.5415363333250941,-0.8419392010910244,-0.597954130182024],[0.5875705502761263,-0.4661358191544741,0.3948301283500912],[1.9536544499171535,3.29088374993326,2.4877266733637393],[1.7425784507135855,0.6583543078067886,1.977918540604005],[0.7342538681968575,-0.21406180287982465,0.3143341073880277],[1.2594731354647126,-0.0586779757646815,0.9851342820718896],[0.7395401256612286,-0.3489405870164167,0.34116611437538247],[0.1624650671391369,-0.6304697906997925,-0.22230603235906155],[-0.25336779493711453,-0.7996740461208021,-0.5442901162073152],[-0.5641471831556505,-0.8905892308663779,-0.758946172106151],[-0.5194873022749671,-0.761414183467214,-0.705282158131442],[-0.1854439990320326,-0.790195078416958,-0.43696208825789723],[-0.031465570429112945,-0.8246255564494296,-0.30280205332112503],[-0.03935386990410555,-0.7762104777448092,-0.30280205332112503],[-0.04093997908008434,-0.7762104777448092,-0.30280205332112503],[0.042341091061913486,-0.7385300469722175,-0.2491380393464161],[0.1873594862835136,-0.1781384931742038,0.3143341073880277],[1.3093818276524243,-0.07642252702663759,1.3876143868822066],[1.6870481006789921,0.2663283001184942,1.816926498679878],[-1.2445904703856807,-0.6468268837656919,-1.1077622629417592],[-0.8446074825030021,-0.9092649071573529,-0.9467702210176322],[-1.0127097293535383,-0.9766398771578672,-1.1077622629417592],[-0.7986958043205294,-0.8664071180607443,-0.8931062070429232],[-0.8888874442136775,-0.5776620315707578,-0.5979541301820243],[-0.7986958043205294,-0.5159540031607983,-0.6516181441567331],[-0.3881508079329523,-0.4989059925861666,-0.46379409524525184],[-0.17062231257263033,-0.4433597454828533,-0.3296340603084794],[1.6467351280183482,0.245486110910452,2.0852465685534223],[-0.3764893017857146,-0.8477397542946444,-0.35646606729583397],[0.03799449699573856,-0.786854910333341,-0.03448198344758022],[0.48402341010024974,-0.6634119600505908,0.502158156299509],[1.1944407657860494,-0.05368728252131483,1.5486064288063335],[0.6369904361459329,-0.6139343450781181,0.7436462191856992],[0.060934135436454186,-0.7627186386575331,0.1265100584765464],[0.8766200373492135,-0.18365874314931652,0.8509742471351174],[-0.28414872500931393,-0.852343059430231,-0.14181001139699806],[-0.5785772221957188,-0.9266313607805068,-0.35646606729583397],[0.5875705502761263,-0.4661358191544741,0.6094861842489269],[1.9536544499171535,3.29088374993326,2.7023827292625753],[1.7425784507135855,0.6583543078067886,2.1925745965028405],[1.1182641143199648,0.10727033700857741,1.3339503729074975],[1.2594731354647126,-0.0586779757646815,1.1997903379707253],[0.7395401256612286,-0.3489405870164167,0.5558221702742182],[-0.25336779493711453,-0.7996740461208021,-0.3296340603084794],[-0.5641471831556505,-0.8905892308663779,-0.5442901162073153],[-0.031465570429112945,-0.8246255564494296,-0.08814599742228932],[-0.03935386990410555,-0.7762104777448092,-0.08814599742228932],[-0.04093997908008434,-0.7762104777448092,-0.08814599742228932],[0.042341091061913486,-0.7385300469722175,-0.03448198344758022],[0.1873594862835136,-0.1781384931742038,0.5289901632868634],[1.3093818276524243,-0.07642252702663759,1.6022704427810424],[1.6870481006789921,0.2663283001184942,2.031582554578714],[-1.2445904703856807,-0.6468268837656919,-0.8931062070429232],[-0.8446074825030021,-0.9092649071573529,-0.7321141651187965],[-1.0127097293535383,-0.9766398771578672,-0.8931062070429232],[-0.17062231257263033,-0.4433597454828533,-0.7589461721061508],[0.2771694079314941,-0.33991245154403144,-0.3564660672958338],[0.8367873208242255,-0.09827591043712745,0.2338380864259646],[1.6467351280183482,0.245486110910452,1.655934456755751],[1.0031976319809701,-0.02695200214891119,0.5289901632868638],[0.20317424617118784,-0.45772391070995855,-0.3296340603084794],[-0.4413640564135262,-0.8701005684515511,-0.7321141651187965],[-0.9182612602053484,-0.8852055263366392,-1.0004342349923412],[-0.9619857611803992,-0.8777087290864568,-1.05409824896705],[-0.7066886787965648,-0.8214963798060234,-1.05409824896705],[-0.3764893017857146,-0.8477397542946444,-0.7857781790935053],[0.03799449699573856,-0.786854910333341,-0.46379409524525184],[0.48402341010024974,-0.6634119600505908,0.07284604450183764],[1.1944407657860494,-0.05368728252131483,1.1192943170086618],[1.2465447175615063,-0.02277006867868208,1.1729583309833709],[0.6369904361459329,-0.6139343450781181,0.3143341073880277],[0.060934135436454186,-0.7627186386575331,-0.30280205332112503],[-0.3881508079329523,-0.8078406128384907,-0.6784501511440875],[-0.006684124969750465,-0.5900112652167527,-0.597954130182024],[1.14578017986174,0.07949623551281783,0.6363181912362816],[0.8766200373492135,-0.18365874314931652,0.42166213533744595],[0.3130409405160333,-0.5530580581277154,-0.08814599742228932],[-0.28414872500931393,-0.852343059430231,-0.5711221231946697],[-0.5785772221957188,-0.9266313607805068,-0.7857781790935053],[-0.8485428674344481,-0.869196703614402,-0.9467702210176322],[-0.5415363333250941,-0.8419392010910244,-0.8126101860808598],[0.5875705502761263,-0.4661358191544741,0.1801740724512555],[1.3761371864595158,0.09277207119635546,1.1461263239960164],[1.9536544499171535,3.29088374993326,2.273070617464904],[1.7425784507135855,0.6583543078067886,1.7632624847051692],[1.1182641143199648,0.10727033700857741,0.904638261109826],[0.6907904138033981,-0.24284220885751717,0.3143341073880277],[-0.6356565510000679,-0.7387159785947904,-0.8931062070429232],[-0.6801963279605457,-0.6959971798038134,-1.0809302559544045],[0.2246164990450226,-0.44646374006560857,-0.46379409524525184],[0.7342538681968575,-0.21406180287982465,0.09967805148919201],[1.4071007862690308,0.20839366902975748,1.011966289059244],[1.2594731354647126,-0.0586779757646815,0.7704782261730538],[0.7395401256612286,-0.3489405870164167,0.12651005847654673],[0.1624650671391369,-0.6304697906997925,-0.43696208825789723],[-0.25336779493711453,-0.7996740461208021,-0.7589461721061508],[-0.5641471831556505,-0.8905892308663779,-0.9736022280049867],[-0.4953198461770406,-0.7239150390827062,-0.9467702210176322],[0.26712926233356066,-0.3392430488055639,-0.4101300812705429],[0.731598883874801,-0.05722377288359861,0.1801740724512555],[0.5717936396732016,-0.1250080124911965,-0.14181001139699806],[-0.08989142323615905,-0.46889863348831357,-0.7589461721061508],[-0.4513915964127304,-0.5951260351181809,-1.0004342349923412],[-0.5194873022749671,-0.761414183467214,-0.9199382140302778],[-0.1854439990320326,-0.790195078416958,-0.6516181441567329],[-0.031465570429112945,-0.8246255564494296,-0.5174581092199607],[-0.03935386990410555,-0.7762104777448092,-0.5174581092199607],[-0.04093997908008434,-0.7762104777448092,-0.5174581092199607],[0.042341091061913486,-0.7385300469722175,-0.46379409524525184],[0.1873594862835136,-0.1781384931742038,0.09967805148919201],[1.3093818276524243,-0.07642252702663759,1.1729583309833709],[1.6870481006789921,0.2663283001184942,1.6022704427810424],[0.8037041732314744,-0.14643085601036376,0.1533420654639011],[0.24094283319470108,-0.39582836151825884,-0.49062610223260616],[-0.19672501341436702,-0.49934044425390095,-0.8126101860808598],[-1.2445904703856807,-0.6468268837656919,-1.322418318840595],[-1.0222520562165396,-0.833768844839937,-1.2687543048658858],[-0.8446074825030021,-0.9092649071573529,-1.1614262769164678],[-1.0127097293535383,-0.9766398771578672,-1.322418318840595],[-0.7986958043205294,-0.8664071180607443,-1.107762262941759],[-1.173558342589183,-0.7102876324941589,-1.2955863118532402],[-0.4717931350910201,-1.0886033528311814,-0.8126101860808599],[-0.4216426259670589,-1.0773642079850447,-0.8662742000555689],[0.493636213424041,4.179534710672904,2.943870792148766],[2.145653325072409,-0.12061899935716827,1.8437585056672323],[0.05240110961795774,-1.0371075057162507,-0.38329807428318835],[2.5238799996712644,0.21595635526387597,2.541390687338449],[2.869055008195434,0.5335962671915999,3.024366813110829],[-0.45391628616030605,-1.1387843540996991,-0.758946172106151],[-0.40473872730124333,-1.1652310187187203,-0.8126101860808599],[-0.6051577470938821,-1.3495303303407755,-0.8126101860808599],[-0.6081608898845143,-1.3495303303407755,-0.8126101860808599],[0.01890929158385038,-0.7812190184680546,-0.38329807428318835],[0.6428869883898514,-0.40626644790106864,0.260670093413319],[0.11181535139023327,-0.6425474003711937,-0.1954740253717072],[-0.5991817794087076,-0.7458030172658379,-0.8126101860808599],[-0.3788093759116858,-0.7587496525157208,-0.597954130182024],[0.4875310346182986,-0.6724503639360571,-0.1954740253717072],[1.2465447175615063,-0.27446989909094127,0.9851342820718896],[1.2660494114462124,-0.35246852036779974,0.8778062541224717],[0.542668507401169,-0.667627265863333,-0.16864201838435244],[0.2019676819503495,-0.8322252823164472,-0.5174581092199607],[-0.3010124694773572,-0.9478133855643233,-0.6247861371693786],[0.059517650143344196,-0.7875018203574407,-0.2491380393464161],[0.6046072101956821,-0.0990269715081911,0.5826541772615725],[1.8876954228567329,0.2663283001184942,1.9510865336166505],[0.6774664739798013,-0.4915564981664906,0.20700607943860985],[-0.14884384910651016,-0.5999756599246974,-0.5174581092199607],[-0.8888874442136775,-0.44702764708397064,-0.8394421930682143],[0.13944691610457013,-0.6245158225150226,-0.46379409524525184],[1.0831833471635532,-0.6006526417299628,0.3679981213627368],[-0.4463636631456914,-1.1009366948855033,-0.8394421930682143],[-0.1310947004980235,-0.9440047822553943,-0.758946172106151],[-0.6021647329659613,-0.9614203775697214,-0.8931062070429232],[-0.9225380291947542,-0.6822521754368867,-1.0004342349923412],[-0.4717931350910201,-1.0886033528311814,-0.5979541301820243],[-0.4216426259670589,-1.0773642079850447,-0.6516181441567331],[0.32152299168618537,-0.9616787992989253,-0.22230603235906155],[0.6823985985722295,-0.8671926516614369,0.07284604450183764],[1.1395056226281413,-0.7011257631656956,0.5558221702742182],[1.5985173118856368,-0.5095746292912462,1.1461263239960162],[0.493636213424041,4.179534710672904,3.1585268480476016],[2.145653325072409,-0.12061899935716827,2.0584145615660683],[1.7221323794597168,-0.44830227497914976,1.307118365920143],[1.4560289004637408,-0.5642538067042837,0.9583022750845352],[1.2390715967864228,-0.622588294688113,0.663150198223636],[0.8950564064163856,-0.7575009401392697,0.3143341073880277],[0.6774664739798013,-0.8790245528769726,0.1533420654639011],[0.3119749609911981,-0.9977477004328725,-0.14181001139699806],[-0.15966627406052908,-1.1839949544649864,-0.43696208825789745],[-0.46664861142143294,-1.2952129922458286,-0.5711221231946697],[0.05240110961795774,-1.0371075057162507,-0.16864201838435244],[1.189693035258651,-0.9722529421550578,0.8241422401477626],[1.8767887573329576,-0.4532849001836671,1.7632624847051692],[2.5238799996712644,0.21595635526387597,2.7560467432372846],[2.869055008195434,0.5335962671915999,3.239022869009665],[2.175279070002734,-0.3418531816163307,2.273070617464904],[1.1817232659523509,-0.9395119848034408,0.9314702680971805],[0.6369904361459329,-1.1037019540796003,0.28750210040067337],[0.11714526439534825,-1.0923377546312991,-0.2759700463337705],[-0.19861920377647163,-1.1150946361498997,-0.4906261022326064],[-0.45391628616030605,-1.1387843540996991,-0.5442901162073153],[-0.40473872730124333,-1.1652310187187203,-0.5979541301820243],[1.8866107685994127,-0.48924011531564665,1.816926498679878],[0.3495657602052964,-1.2190818774765613,0.01918203052712853],[-0.5359725041423951,-1.382432403983353,-0.5711221231946697],[-0.6051577470938821,-1.3495303303407755,-0.5979541301820243],[-0.6081608898845143,-1.3495303303407755,-0.5979541301820243],[0.01890929158385038,-0.7812190184680546,-0.16864201838435244],[0.6428869883898514,-0.40626644790106864,0.47532614931215467],[0.11181535139023327,-0.6425474003711937,0.01918203052712853],[-0.5991817794087076,-0.7458030172658379,-0.5979541301820243],[-0.3788093759116858,-0.7587496525157208,-0.38329807428318835],[0.4875310346182986,-0.6724503639360571,0.01918203052712853],[1.2465447175615063,-0.27446989909094127,1.1997903379707253],[1.2660494114462124,-0.35246852036779974,1.0924623100213073],[0.542668507401169,-0.667627265863333,0.04601403751448326],[0.2019676819503495,-0.8322252823164472,-0.30280205332112503],[-0.3010124694773572,-0.9478133855643233,-0.4101300812705429],[0.059517650143344196,-0.7875018203574407,-0.03448198344758022],[0.6046072101956821,-0.0990269715081911,0.7973102331604083],[1.8876954228567329,0.2663283001184942,2.1657425895154865],[0.6774664739798013,-0.4915564981664906,0.42166213533744556],[-0.14884384910651016,-0.5999756599246974,-0.30280205332112503],[-0.8888874442136775,-0.44702764708397064,-0.6247861371693786],[0.13944691610457013,-0.6245158225150226,-0.2491380393464161],[1.0831833471635532,-0.6006526417299628,0.5826541772615725],[1.5751892937833551,-0.5326797811535089,1.307118365920143],[-0.4463636631456914,-1.1009366948855033,-0.6247861371693786],[-0.1310947004980235,-0.9440047822553943,-0.5442901162073153],[-0.6021647329659613,-0.9614203775697214,-0.6784501511440875],[-0.9225380291947542,-0.6822521754368867,-0.7857781790935053],[-0.4717931350910201,-1.0886033528311814,-1.0272662419796956],[-0.4216426259670589,-1.0773642079850447,-1.0809302559544045],[0.493636213424041,4.179534710672904,2.72921473624993],[2.145653325072409,-0.12061899935716827,1.6291024497683968],[1.7221323794597168,-0.44830227497914976,0.8778062541224717],[0.6589033481916174,-1.1441136604887112,-0.22230603235906155],[1.189693035258651,-0.9722529421550578,0.3948301283500912],[2.5238799996712644,0.21595635526387597,2.326734631439613],[2.869055008195434,0.5335962671915999,2.8097107572119935],[-0.45391628616030605,-1.1387843540996991,-0.9736022280049867],[0.3495657602052964,-1.2190818774765613,-0.4101300812705429],[-0.5359725041423951,-1.382432403983353,-1.0004342349923412],[0.01890929158385038,-0.7812190184680546,-0.597954130182024],[0.6428869883898514,-0.40626644790106864,0.04601403751448326],[2.0429344150734825,-0.4028842282210248,1.3607823798948522],[1.8900409690062647,-0.4742995742828667,1.011966289059244],[0.11181535139023327,-0.6425474003711937,-0.4101300812705429],[-0.5991817794087076,-0.7458030172658379,-1.0272662419796956],[-0.3788093759116858,-0.7587496525157208,-0.8126101860808598],[0.4875310346182986,-0.6724503639360571,-0.4101300812705429],[1.2465447175615063,-0.27446989909094127,0.7704782261730538],[1.2660494114462124,-0.35246852036779974,0.663150198223636],[0.542668507401169,-0.667627265863333,-0.38329807428318813],[0.2019676819503495,-0.8322252823164472,-0.7321141651187965],[-0.3010124694773572,-0.9478133855643233,-0.8394421930682143],[0.059517650143344196,-0.7875018203574407,-0.46379409524525184],[0.6046072101956821,-0.0990269715081911,0.3679981213627368],[1.8876954228567329,0.2663283001184942,1.736430477717815],[0.6774664739798013,-0.4915564981664906,-0.007649976460225844],[-0.14884384910651016,-0.5999756599246974,-0.7321141651187965],[-0.8888874442136775,-0.44702764708397064,-1.05409824896705],[0.13944691610457013,-0.6245158225150226,-0.6784501511440875],[1.0831833471635532,-0.6006526417299628,0.1533420654639011],[-0.4463636631456914,-1.1009366948855033,-1.05409824896705],[-0.1310947004980235,-0.9440047822553943,-0.9736022280049867],[-0.6021647329659613,-0.9614203775697214,-1.107762262941759],[-0.9225380291947542,-0.6822521754368867,-1.2150902908911767]],"dual_coef":[[0.5,0.08070784049442818,0.5,0.5,0.11171349340703125,0.0876519441523564,0.5,0.5,0.06274119259034805,0.23833131730796045,0.0782602196982499,0.25,0.25,0.024754941152623784,0.25,0.0,0.25,0.25,0.2308507604061982,0.0,0.0,0.22092695517016414,0.22448688583418525,0.25,0.25,0.25,0.10775565869250901,0.0,0.044714868326784,0.10914061790584487,0.25,0.0,0.14510832338922203,0.25,0.0,0.053335906694567004,0.25,0.16756758034771546,0.25,0.1452297756481577,0.25,0.25,-0.3126695684969595,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.5,-0.5,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.5,-0.0,-0.0,-0.5,-0.0,-0.0,-0.0,-0.25,-0.25,-0.25,-0.25,-0.25,-0.0,-0.0,-0.0,-0.25,-0.25,-0.0,-0.0,-0.06475895965989005,-0.0,-0.0,-0.25,-0.25,-0.25,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.25,-0.0,-0.09029253754227501,-0.25,-0.0,-0.0,-0.25,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.25,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.25,-0.25,-0.04016954973535996,-0.0,-0.0,-0.0,-0.0,-0.0,-0.25,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.1933072358028486,-0.25,-0.1820804299810126,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.25,-0.0,-0.0,-0.0,-0.0,-0.0,-0.25,-0.0,-0.0,-0.0,-0.0,-0.25,-0.0,-0.0,-0.5,-0.0,-0.0,-0.0,-0.5,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.5,-0.29252564680785587,-0.0,-0.0,-0.5,-0.0,-0.0,-0.0,-0.0,-0.0,-0.16805535917085046,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.25,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.06734795011179433,-0.0,-0.0,-0.25,-0.25,-0.25,-0.0,-0.0,-0.0,-0.0,-0.0,-0.11162208986370642,-0.09334470370671186,-0.10834072683969477,-0.0,-0.0,-0.0,-0.0,-0.18158243238717203,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.25,-0.25,-0.0,-0.25,-0.25,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.25,-0.0,-0.0,-0.25,-0.0,-0.06845755013690957,-0.25,-0.15380307424663806,-0.0,-0.2347687440334835,-0.0,-0.06483554124386212,-0.21136288913004156,-0.0,-0.0,-0.12385472332961281,-0.25,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.25,-0.25,-0.0,-0.0,-0.25,-0.25,-0.0,-0.0,-0.0,-0.0,-0.25],[0.5,0.038659768253793234,0.4182532546015001,0.4537955392654798,0.09844695275828885,0.04624711877708757,0.5,0.5,0.15235773058612165,0.25,0.13480273774665405,0.25,0.25,0.0,0.25,0.25,0.25,0.25,0.10481789371676205,0.14953972693045034,0.014830553010054955,0.0,0.25,0.24415020777827176,0.25,0.15856920702249572,0.0,0.24858814716740466,0.13055307554558837,0.0,0.25,0.0644854982356862,0.0,0.25,0.08923665144735203,0.1038362569704921,0.25,0.0,0.25,0.22873111119485004,0.25,0.25,0.0,0.5,0.5,0.5,0.5,0.5,0.5,0.002535254469115013,0.5,0.5,0.5,0.5,0.058705499006627464,0.5,0.5,0.5,0.5,0.5,0.48265796734073135,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.0,0.5,0.5,0.0,0.5,0.5,0.5,0.0,0.0,0.0,0.0,0.25,0.25,0.25,0.25,0.0,0.25,0.011465381791048026,0.25,0.0,0.25,0.25,0.25,0.25,0.0,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.0,0.25,0.25,0.0,0.25,0.25,0.0,0.20597105422045314,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.09160838959469611,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.0523104587457388,0.25,0.0,0.0,0.15447686119064502,0.03627080892211342,0.25,0.25,0.25,0.0,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.0,0.14855423452601269,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.0,0.25,0.25,0.25,0.25,0.25,0.0,0.25,0.25,0.25,0.25,0.0,-0.5,-0.5,-0.41477859922911087,-0.5,-0.5,-0.026301613167372354,-0.42609635142490876,-0.5,-0.5,-0.032209890722803475,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.2290145475084867,-0.25,-0.25,-0.25,-0.25,-0.1881666052667643,-0.25,-0.25,-0.0,-0.25,-0.013742142110372566,-0.25,-0.0,-0.0,-0.229749980168692,-0.25,-0.25,-0.25,-0.25,-0.18449618020867015,-0.0,-0.0,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.0,-0.0,-0.0,-0.25,-0.0,-0.25,-0.0,-0.0,-0.25,-0.25,-0.0,-0.0,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25,-0.25]],"intercept":[0.2772160960380474,0.10508626663534086,-0.1510259270184896],"n_support":[42,136,128],"gamma":1,"area_range":[0.0008984375,0.19326822916666667],"training_samples":235,"selection":{"scope":"color_specific","C":1,"gamma":1,"stand_weight":1.0,"bottom_row_training_jitter_px":8,"grouped":{"n":197,"correct_height":187,"correct_action":188,"standard":72,"standard_swapped":1,"special":125,"special_missed":8},"grouped_new":{"n":69,"correct_height":62,"correct_action":61,"standard":29,"standard_swapped":0,"special":40,"special_missed":8}},"default_margin":0.15,"calibration_date":"2026-11-27"}}')
PALETTES = json.loads('{"red":{"median_hsv":[178.0,228.0,152.0],"standard_photos_used":53,"standard_photos_by_session":{"baseline_20261115":34,"reviewed_20261122":19},"sampling_method":"equal_weight_per_photo_strong_foreground_median; circular_hue_180","input_resolution_wh":[320,240],"provenance":"2026-11-15 baseline plus 2026-11-22 captures, including visually reviewed far views; no converted images used"},"green":{"median_hsv":[75.0,196.0,83.0],"standard_photos_used":86,"standard_photos_by_session":{"baseline_20261115":43,"reviewed_20261122":43},"sampling_method":"equal_weight_per_photo_strong_foreground_median; circular_hue_180","input_resolution_wh":[320,240],"provenance":"2026-11-15 baseline plus 2026-11-22 captures, including visually reviewed far views; no converted images used"}}')

"""Shared extraction/rendering code embedded into the single-file Pi program."""

def parking_board_mask(rgb, calibration=None):
    """Return a uint8 mask of parking-board pixels that must retain their RGB."""
    if calibration is None:
        calibration = MODELS['red']['parking_board']
    # Pink board faces and red pillars overlap in hue under the car camera.
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    material = cv2.inRange(hsv, (149, 48, 30), (179, 255, 255))
    material |= cv2.inRange(hsv, (0, 48, 30), (15, 255, 255))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(material, connectivity=8)
    protected = np.zeros(material.shape, np.uint8)
    kernel = np.ones((3, 3), np.uint8)

    def core(pixels):
        return cv2.morphologyEx(pixels.astype(np.uint8), cv2.MORPH_OPEN, kernel,
                                borderType=cv2.BORDER_CONSTANT, borderValue=0)

    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area < 6:
            continue
        roi = np.s_[y:y+h, x:x+w]
        component = labels[roi] == label
        r, g, b = cv2.split(rgb[roi].astype(np.int32))
        # Use relative channels so the decision tolerates changes in brightness.
        pink = (component & (100 * b >= calibration['blue_red_percent'] * r)
                & (100 * (b - g) >= calibration['blue_green_excess_percent'] * r)
                & (100 * g >= 10 * r))
        if not pink.any():
            continue
        pink_core = core(pink)
        if not pink_core.any():
            if area > 24 or np.count_nonzero(pink) < area * 0.65:
                continue
            selected = component
        else:
            red = component & (100 * b < calibration['red_core_blue_percent'] * r)
            if core(red).any():
                # A shaded face on a real red pillar can look pink; associate its
                # saturated pixels with the red core in this same component.
                red_core = core(red | (component & (100 * g < 8 * r)))
                pink_distance = cv2.distanceTransform(1 - pink_core, cv2.DIST_L2, 3)
                red_distance = cv2.distanceTransform(1 - red_core, cv2.DIST_L2, 3)
                selected = component & (pink_distance < red_distance)
            else:
                selected = component
        protected[roi][selected] = 255
    return protected


def color_masks(rgb, settings, color, history=None, edge_history=None, board_mask=None):
    if board_mask is None:
        board_mask = parking_board_mask(rgb)
    board_pixels = board_mask != 0
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    c=rgb.astype(np.float32)
    if color=='red':
        strong=cv2.inRange(hsv,(0,settings.s_min,settings.v_min),(12,255,255))|cv2.inRange(hsv,(166,settings.s_min,settings.v_min),(179,255,255))
        weak=cv2.inRange(hsv,(0,settings.weak_s_min,settings.weak_v_min),(18,255,255))|cv2.inRange(hsv,(158,settings.weak_s_min,settings.weak_v_min),(179,255,255))
        plausible=(c[:,:,0]>c[:,:,1]*1.25)&(c[:,:,0]>c[:,:,2]*1.03)
    else:
        strong=cv2.inRange(hsv,(35,settings.s_min,settings.v_min),(90,255,255))
        weak=cv2.inRange(hsv,(30,settings.weak_s_min,settings.weak_v_min),(94,255,255))
        plausible=(c[:,:,1]>c[:,:,0]*1.15)&(c[:,:,1]>c[:,:,2]*1.02)
    plausible &= ~board_pixels
    strong[~plausible]=0;weak[~plausible]=0
    kernel=np.ones((3,3),np.uint8)
    strong=cv2.morphologyEx(strong,cv2.MORPH_CLOSE,kernel)
    # Keep a 1px-wide dark edge, but reject isolated one-pixel color noise by area.
    weak=cv2.morphologyEx(weak,cv2.MORPH_CLOSE,kernel)
    # Closing can bridge a narrow parking-board strip between two pillars.
    strong[board_pixels] = 0
    weak[board_pixels] = 0
    selected=np.zeros(weak.shape,np.uint8)
    for seed,pad in [(strong,settings.grow_pixels),(history,0)]:
        if seed is None:continue
        n,labels,stats,_=cv2.connectedComponentsWithStats(seed,8)
        for i in range(1,n):
            x,y,w,h,area=stats[i]
            if area<settings.min_area:continue
            if min(w,h)<settings.min_size:
                border = x == 0 or x+w == weak.shape[1]
                if edge_history is None or not border:continue
                if not np.any((labels[y:y+h,x:x+w] == i) &
                              (edge_history[y:y+h,x:x+w] != 0)):continue
            x0,y0=max(0,x-pad),max(0,y-pad);x1,y1=min(weak.shape[1],x+w+pad),min(weak.shape[0],y+h+pad)
            _,local=cv2.connectedComponents(weak[y0:y1,x0:x1],8)
            hit=np.unique(local[labels[y0:y1,x0:x1]==i]);hit=hit[hit!=0]
            selected[y0:y1,x0:x1]|=np.isin(local,hit).astype(np.uint8)*255
    contours=cv2.findContours(selected,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
    cv2.drawContours(selected,contours,-1,255,cv2.FILLED)
    selected[board_pixels] = 0
    return selected,weak,strong


def measure_target(d,shape):
    m=d['metrics'];m.update(average_edge_geometry(d))
    x,y,w,h=m['bbox_xywh'];local=np.zeros((h,w),np.uint8)
    # Image-space distance cue for the fixed camera; this is a fraction, not centimeters.
    m['bottom_y'] = (y + h) / shape[0]
    cv2.drawContours(local,[d['foreground_contour']-np.int32([x,y])],-1,255,-1)
    area=int(cv2.countNonZero(local));fraction=area/(shape[0]*shape[1])
    avg=m.get('average_w_over_h') if m.get('average_quad_valid') else None
    m.update(model_area_pixels=area,model_area_fraction=fraction,log_area=float(np.log(max(fraction,1e-12))),
             box_ratio=float(m['oriented_w_over_h']),avg_ratio=float(avg if avg is not None else m['oriented_w_over_h']),
             avg_fallback=avg is None,partial_view=bool(m['touches_image_border']))
    full=dict(d);full['contour']=d['foreground_contour'];full['box']=cv2.boxPoints(cv2.minAreaRect(full['contour']))
    e=np.roll(full['box'],-1,axis=0)-full['box'];length=np.linalg.norm(e,axis=1)
    horizontal=int(np.argmax(np.abs(e[:,0])/np.maximum(length,1e-6)))
    m['full_box_ratio']=float(length[horizontal]/max(length[(horizontal+1)%4],1e-6))
    avg_full=average_edge_geometry(full)
    m['full_avg_ratio']=float(avg_full['average_w_over_h']) if avg_full.get('average_quad_valid') else m['full_box_ratio']
    m['full_avg_fallback']=not avg_full.get('average_quad_valid',False)
    return m


def extract_color(rgb,color,settings=None,history=None,edge_history=None,board_mask=None):
    settings=settings or Settings()
    prepared=color_masks(rgb,settings,color,history,edge_history,board_mask=board_mask)
    _,ds=detect_red(rgb,settings,history,prepared,edge_history=edge_history)
    for d in ds:
        d['metrics']['source_color']=color
        measure_target(d,rgb.shape)
    return prepared,ds


def straight_mask(region):
    points=cv2.findNonZero(region)
    if points is None:return region.copy()
    hull=cv2.convexHull(points);perimeter=cv2.arcLength(hull,True)
    p=cv2.approxPolyDP(hull,.012*perimeter,True)
    if len(p)<4:p=hull
    flat=points.reshape(-1,2)
    extreme=flat[[np.argmin(flat[:,0]),np.argmax(flat[:,0]),np.argmin(flat[:,1]),np.argmax(flat[:,1])]]
    p=cv2.convexHull(np.vstack([p.reshape(-1,2),extreme]).astype(np.int32))
    result=np.zeros_like(region);cv2.fillConvexPoly(result,p,255)
    # Never move the top/bottom or width beyond the actual observed bbox.
    x,y,w,h=cv2.boundingRect(region)
    result[:y]=0;result[y+h:]=0;result[:,:x]=0;result[:,x+w:]=0
    return result


def fill_frame_edge(region, observed, rules):
    """Flatten shallow left/right notches along this current target's rows.

    The observation must actually touch that side of the frame. A notch wider
    than border_fill_pixels, an entirely absent row or another object is not
    bridged. Use observed rather than the convex hull to retain deep gaps.
    """
    gap = int(rules.border_fill_pixels)
    if gap <= 0:
        return region.copy()
    result = region.copy()
    visible = observed != 0
    for reverse in (False,True):
        current = visible[:,::-1] if reverse else visible
        output = result[:,::-1] if reverse else result
        if not current[:,0].any():
            continue
        rows = np.flatnonzero(current.any(axis=1))
        starts = current[rows].argmax(axis=1)
        for row,start in zip(rows,starts):
            if start <= gap:
                output[row,:start+1] = 255
            elif not current[row,0]:
                # Do not let convex-hull straightening fill a much deeper
                # visible background notch at the left/right border.
                output[row,:start] = 0
    return result


def infer_exported(model,metrics):
    x=np.array([metrics[k] for k in model['features']]);z=(x-model['mean'])/model['scale']
    sv=np.asarray(model['support_vectors']);dual=np.asarray(model['dual_coef'])
    kernel=np.exp(-model['gamma']*np.sum((sv-z)**2,axis=1))
    starts=np.r_[0,np.cumsum(model['n_support'])];votes=np.zeros(3,int);scores=[];pairs=[];k=0
    for i in range(3):
        for j in range(i+1,3):
            score=float(kernel[starts[i]:starts[i+1]]@dual[j-1,starts[i]:starts[i+1]])
            score+=float(kernel[starts[j]:starts[j+1]]@dual[i,starts[j]:starts[j+1]])+model['intercept'][k];k+=1
            votes[i if score>0 else j]+=1;scores.append(score);pairs.append((i,j))
    winner=int(np.argmax(votes));margin=min(abs(s) for s,p in zip(scores,pairs) if winner in p) if votes[winner]==2 else 0.
    return model['classes'][winner],float(margin)


def paint_other_color(rgb,region,source,target,palettes):
    # Retain THIS object's shading; take target hue/brightness from standard photos.
    x,y,w,h=cv2.boundingRect(region);patch=rgb[y:y+h,x:x+w]
    hsv=cv2.cvtColor(patch,cv2.COLOR_RGB2HSV);selected=region[y:y+h,x:x+w]!=0
    r,g,b=patch[:,:,0].astype(float),patch[:,:,1].astype(float),patch[:,:,2].astype(float)
    valid=selected & (hsv[:,:,1]>=40)&(hsv[:,:,2]>=10)
    valid &= ((r>1.18*g)&(r>b)) if source=='red' else ((g>1.12*r)&(g>b))
    if not valid.any():return None
    _,labels=cv2.distanceTransformWithLabels((~valid).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    lookup=np.zeros((int(labels.max())+1,3),np.uint8);lookup[labels[valid]]=hsv[valid]
    hsvp=lookup[labels];src=np.array(palettes[source]['median_hsv']);dst=np.array(palettes[target]['median_hsv'])
    hsvp[:,:,0]=int(dst[0])
    hsvp[:,:,1]=np.clip(hsvp[:,:,1].astype(float)*dst[1]/max(src[1],1),60,255).astype(np.uint8)
    hsvp[:,:,2]=np.clip(hsvp[:,:,2].astype(float)*dst[2]/max(src[2],1),10,255).astype(np.uint8)
    return x,y,cv2.cvtColor(hsvp,cv2.COLOR_HSV2RGB)


def process_frame(rgb,reference=None,settings=None,rules=None,tracker=None,models=None,board_mask=None):
    begin=time.perf_counter()
    if rgb.shape!=(240,320,3):raise ValueError('Expected native 320x240 RGB input; got {}'.format(rgb.shape))
    settings=settings or Settings();rules=rules or Rules()
    models=MODELS if models is None else models
    if board_mask is None:
        board_mask = parking_board_mask(rgb, models['red'].get('parking_board'))
    all_ds=[];masks={};weak_masks={};trackers=tracker
    for color in ['red','green']:
        tr=trackers[color] if trackers is not None else None
        hint=tr.hint(rgb.shape) if tr else None
        edge_hint=tr.hint(rgb.shape,locked_only=True) if tr else None
        prepared,ds=extract_color(rgb,color,settings,hint,edge_history=edge_hint,board_mask=board_mask)
        for d in ds:
            m=d['metrics'];model=models[color];label,margin=infer_exported(model,m)
            m.update(model_label=label,model_margin=margin,classification_ratio=m['avg_ratio'],
                     model_outside_training_range=bool(not model['area_range'][0]<=m['model_area_fraction']<=model['area_range'][1]),
                     decision_reason='area_plus_selected_aspect_model')
            m['decision']='UNKNOWN-KEEP' if margin<rules.model_margin else {'tall':'TALL-TEXTURE','stand':'NORMAL-KEEP','low':'SHORT-TEXTURE'}[label]
            m['changed_pixels']=0
        if tr:tr.update(ds,rgb,settings,prepared[1])
        masks[color]=prepared[0];weak_masks[color]=prepared[1];all_ds+=ds
    all_ds.sort(key=lambda d:d['metrics']['bbox_xywh'][0])
    protected = board_mask.copy()
    for i,d in enumerate(all_ds,1):
        d['metrics']['id']=i
        if d['metrics']['decision'].endswith('KEEP'):
            cv2.drawContours(protected,[d['foreground_contour']],-1,255,-1)
    out=rgb.copy();changed=np.zeros(rgb.shape[:2],np.uint8)
    for d in all_ds:
        m=d['metrics'];source=m['source_color'];target='green' if source=='red' else 'red'
        m['target_color']=source
        if not m['decision'].endswith('TEXTURE'):continue
        region=d.get('render_mask')
        if region is None:
            region=np.zeros(rgb.shape[:2],np.uint8);cv2.drawContours(region,[d['foreground_contour']],-1,255,-1)
        region=straight_mask(region) if rules.straight_edges else region.copy()
        if m.get('edge_protection_active'):
            observed=np.zeros(rgb.shape[:2],np.uint8)
            cv2.drawContours(observed,[d['foreground_contour']],-1,255,-1)
            before=cv2.countNonZero(region)
            region=fill_frame_edge(region,observed,rules)
            m['border_fill_pixels_added']=max(0,cv2.countNonZero(region)-before)
        region[protected!=0]=0
        # Do not recolor another actual opposite-color object, even when touching.
        region[masks[target]!=0]=0
        if trackers is not None and not trackers[source].legacy_mode:
            # A thin opposite-color strip may be too narrow to form a detection,
            # but is still current color evidence and must survive edge filling.
            region[weak_masks[target]!=0]=0
        if not region.any():continue
        result=paint_other_color(rgb,region,source,target,PALETTES if reference is None else reference)
        if result is None:continue
        x,y,paint=result;h,w=paint.shape[:2];selected=region[y:y+h,x:x+w]!=0
        out[y:y+h,x:x+w][selected]=paint[selected];changed|=region
        m['target_color']=target;m['changed_pixels']=int(cv2.countNonZero(region))
        m['render_bbox_xywh']=list(cv2.boundingRect(region))
    process_frame.last_parking_board_mask = board_mask
    process_frame.last_color_masks=masks
    process_frame.last_timing_ms=(time.perf_counter()-begin)*1000
    return out,changed,all_ds

class PillarColorProcessor:
    """Synchronous DonkeyCar part: native RGB frame in, converted RGB frame out.

    Each frame's confident tall/short result changes color immediately; normal
    or uncertain results retain the original color. There is no initial waiting
    period and no permanent full-view lock, so a target can be recognized again
    immediately after occlusion or an earlier uncertain classification.

    Consecutive complete-view swap results qualify side-edge protection only.
    Once qualified, a target reaching the left/right border can retain its swap
    despite clipped height evidence, with shallow notches extended by at most
    border_fill_pixels. Both directions read the ORIGINAL frame.

    The recorder must call this before resizing 320x240 capture frames for its Tub.
    Tracking continues between frames; create one instance for a recording run.
    No camera, motor, display or file writer is created by this class.

    ``model_dir`` is optional. Leaving it unset uses the embedded trained models
    and palettes; setting it loads models.json and palettes.json from that folder.
    """

    def __init__(self, settings=None, rules=None, model_dir=None):
        self.settings = settings if settings is not None else Settings()
        self.rules = rules if rules is not None else Rules()
        self.models, self.palettes = MODELS, PALETTES
        if model_dir is not None:
            folder = Path(model_dir).expanduser()
            try:
                self.models = json.loads((folder / 'models.json').read_text(encoding='utf-8'))
                self.palettes = json.loads((folder / 'palettes.json').read_text(encoding='utf-8'))
            except (OSError, ValueError) as exc:
                raise ValueError('Cannot load pillar-color resources from {}: {}'.format(
                    folder, exc)) from exc
        if not isinstance(self.models, dict) or not isinstance(self.palettes, dict):
            raise ValueError('Pillar-color models and palettes must be JSON objects')
        for color in ('red', 'green'):
            if color not in self.models or color not in self.palettes:
                raise ValueError('Pillar-color resources are missing {}'.format(color))
            model = self.models[color]
            required = ('features', 'classes', 'mean', 'scale', 'support_vectors',
                        'dual_coef', 'intercept', 'n_support', 'gamma', 'area_range')
            missing = [name for name in required if name not in model]
            if missing:
                raise ValueError('{} model is missing {}'.format(color, ', '.join(missing)))
            if set(model['classes']) != {'low', 'stand', 'tall'}:
                raise ValueError('{} model must classify low, stand and tall'.format(color))
            if ('median_hsv' not in self.palettes[color] or
                    len(self.palettes[color]['median_hsv']) != 3):
                raise ValueError('{} palette must contain three HSV values'.format(color))
        self.tracker = {color: Stabilizer(self.rules) for color in ('red', 'green')}
        self.last_parking_board_mask = None
        self.last_changed_mask = None
        self.last_detections = []
        self.last_timing_ms = 0.0

    def run(self, rgb):
        if rgb is None:
            return None
        if not isinstance(rgb, np.ndarray):
            raise TypeError('Expected a NumPy RGB image')
        if rgb.shape != (240, 320, 3) or rgb.dtype != np.uint8:
            raise ValueError('Expected uint8 native 320x240 RGB input; got {} {}'.format(
                rgb.shape, rgb.dtype))
        start = time.perf_counter()
        board_mask = parking_board_mask(rgb, self.models['red'].get('parking_board'))
        out, mask, detections = process_frame(
            rgb, reference=self.palettes, settings=self.settings, rules=self.rules,
            tracker=self.tracker, models=self.models, board_mask=board_mask)
        self.last_parking_board_mask = board_mask
        self.last_changed_mask = mask
        self.last_detections = detections
        self.last_timing_ms = (time.perf_counter() - start) * 1000
        return out

    def reset(self):
        for tracker in self.tracker.values():
            tracker.reset()
        self.last_parking_board_mask = None
        self.last_changed_mask = None
        self.last_detections = []
        self.last_timing_ms = 0.0

    def shutdown(self):
        self.reset()


"""UI and saving for the standalone bidirectional Raspberry Pi program."""

def save_result(output_dir,rgb,out,mask,detections,reference,settings,rules,source=None):
    output_dir=Path(output_dir).expanduser();output_dir.mkdir(parents=True,exist_ok=True)
    prefix=output_dir/datetime.now().strftime('dual_%Y%m%d_%H%M%S_%f')
    for suffix,pixels in [('raw',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)),('converted',cv2.cvtColor(out,cv2.COLOR_RGB2BGR)),
                           ('mask',mask),('debug',debug_view(out,detections)),
                           ('red_mask',process_frame.last_color_masks['red']),('green_mask',process_frame.last_color_masks['green'])]:
        write_png(Path(str(prefix)+'_'+suffix+'.png'),pixels)
    Path(str(prefix)+'.json').write_text(json.dumps({'source':source,'program_version':'recording_color_swap_320x240',
        'width':320,'height':240,'settings':asdict(settings),'rules':asdict(rules),'palettes':reference or PALETTES,
        'frame_processing_ms':process_frame.last_timing_ms,
        'targets':[d['metrics'] for d in detections]},indent=2),encoding='utf-8')
    print('Saved {}_*'.format(prefix));return prefix


def debug_view(rgb,detections):
    view=np.full((240+30+len(detections)*34,640,3),25,np.uint8)
    view[:240,:320]=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    for index,d in enumerate(detections):
        m=d['metrics'];x,y,w,h=m['bbox_xywh'];color=(255,80,255) if m['source_color']=='red' else (0,200,255)
        cv2.drawContours(view,[d['foreground_contour']],-1,color,1)
        cv2.putText(view,'#{} {}'.format(m['id'],m['model_label']),(x,max(y-3,12)),0,.32,color,1)
        text='#{} {} -> {} {} gap={:.2f}'.format(m['id'],m['source_color'],m['target_color'],m['decision'],m['model_margin'])
        cv2.putText(view,text,(5,258+34*index),0,.40,(235,235,235),1)
        text='A={} ({:.4f}) box={:.3f} avg={:.3f} fullavg={:.3f}'.format(m['model_area_pixels'],m['model_area_fraction'],m['box_ratio'],m['avg_ratio'],m['full_avg_ratio'])
        cv2.putText(view,text,(5,273+34*index),0,.36,(235,235,235),1)
    return view


class DualPreview:
    ORIGINAL='Original 320x240'
    RESULT='Bidirectional color | S save | D debug | C reset | Q exit'
    DEBUG='Area / average aspect debug'
    RED='Red mask 320x240';GREEN='Green mask 320x240'
    def __init__(self,args,settings,rules):
        self.args,self.settings,self.rules=args,settings,rules
        self.tracker={c:Stabilizer(rules) for c in ['red','green']}
        self.show_debug=args.debug;self.started=self.last_print=time.monotonic();self.times=deque(maxlen=120)
        for name in [self.ORIGINAL,self.RESULT]:cv2.namedWindow(name,cv2.WINDOW_AUTOSIZE)
    def run(self,rgb):
        now=time.monotonic()
        if rgb is None:
            if now-self.started>10:raise RuntimeError('No image after 10 seconds')
            return
        out,mask,ds=process_frame(rgb,PALETTES,self.settings,self.rules,self.tracker)
        self.times.append(process_frame.last_timing_ms)
        cv2.imshow(self.ORIGINAL,cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR));cv2.imshow(self.RESULT,cv2.cvtColor(out,cv2.COLOR_RGB2BGR))
        if self.show_debug:
            cv2.imshow(self.DEBUG,debug_view(out,ds))
            cv2.imshow(self.RED,process_frame.last_color_masks['red']);cv2.imshow(self.GREEN,process_frame.last_color_masks['green'])
        if now-self.last_print>=1:
            print(' | '.join('{} A={} avg={:.3f} {} -> {} {} gap={:.2f}'.format(d['metrics']['id'],d['metrics']['model_area_pixels'],
                d['metrics']['avg_ratio'],d['metrics']['source_color'],d['metrics']['target_color'],d['metrics']['decision'],d['metrics']['model_margin']) for d in ds) or 'No color target')
            print('Processing {:.1f} ms | median {:.1f} ms | p95 {:.1f} ms (capture/display/save excluded)'.format(self.times[-1],np.median(self.times),np.percentile(self.times,95)))
            self.last_print=now
        key=cv2.waitKey(1)&255
        if key in [ord('s'),ord('S')]:
            try:save_result(self.args.output_dir,rgb,out,mask,ds,PALETTES,self.settings,self.rules)
            except (OSError,cv2.error) as exc:print('Save failed:',exc)
        elif key in [ord('c'),ord('C')]:
            for tr in self.tracker.values():tr.reset()
            print('Both color trackers cleared')
        elif key in [ord('d'),ord('D')]:
            if self.show_debug:
                for name in [self.DEBUG,self.RED,self.GREEN]:cv2.destroyWindow(name)
            self.show_debug=not self.show_debug
        elif key in [ord('q'),ord('Q'),27]:raise KeyboardInterrupt
        if cv2.getWindowProperty(self.RESULT,cv2.WND_PROP_VISIBLE)<1:raise KeyboardInterrupt
    def shutdown(self):cv2.destroyAllWindows()


def build_parser(default_rules=None):
    rules=default_rules or Rules();settings=Settings()
    p=argparse.ArgumentParser(description='320x240 bidirectional special-pillar color replacement. No height change.')
    p.add_argument('--image',type=Path);p.add_argument('--no-window',action='store_true');p.add_argument('--debug',action='store_true')
    p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent/'captures_color_processor_320x240')
    p.add_argument('--model-margin',type=float,default=rules.model_margin)
    p.add_argument('--switch-frames',type=int,default=rules.switch_frames)
    p.add_argument('--confirm-frames',type=int,default=rules.confirm_frames,
                   help='Consecutive complete-view swaps to qualify side-edge protection only (default: 5)')
    p.add_argument('--min-area',type=int,default=settings.min_area);p.add_argument('--min-size',type=int,default=settings.min_size)
    p.add_argument('--grow-pixels',type=int,default=settings.grow_pixels)
    p.add_argument('--no-straight-edges',action='store_true',default=not rules.straight_edges)
    return p


def main():
    p=build_parser();args=p.parse_args()
    if not 0<=args.model_margin<=3:p.error('model-margin must be 0..3')
    if not 1<=args.switch_frames<=30:p.error('switch-frames must be 1..30')
    if not 1<=args.confirm_frames<=30:p.error('confirm-frames must be 1..30')
    if not 1<=args.min_area<=10000 or not 2<=args.min_size<=240:p.error('invalid min-area or min-size')
    if not 0<=args.grow_pixels<=12:p.error('grow-pixels must be 0..12')
    rules=Rules(model_margin=args.model_margin,switch_frames=args.switch_frames,
                confirm_frames=args.confirm_frames,straight_edges=not args.no_straight_edges)
    settings=Settings(min_area=args.min_area,min_size=args.min_size,grow_pixels=args.grow_pixels)
    print('Running file:',Path(__file__).resolve());print('ACTIVE 320x240 RGB; no height changes; special RED <-> GREEN; standard colors retained')
    print('Rules:',asdict(rules));print('Color detection:',asdict(settings))
    for c in ['red','green']:print(c,'features:',MODELS[c]['features'],'standard reference HSV:',PALETTES[c]['median_hsv'])
    if args.image:
        # A still image has no temporal history. Keep single-photo diagnostics
        # instantaneous; the live preview and recording use confirmed tracks.
        rgb=read_rgb(args.image);out,mask,ds=process_frame(rgb,PALETTES,settings,rules)
        save_result(args.output_dir,rgb,out,mask,ds,PALETTES,settings,rules,str(args.image))
        if not args.no_window:
            try:
                cv2.imshow('Photo result',cv2.cvtColor(out,cv2.COLOR_RGB2BGR));cv2.waitKey(0)
            finally:cv2.destroyAllWindows()
        return
    if args.no_window:p.error('--no-window requires --image')
    if sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):p.error('Open Raspberry Pi desktop/VNC to view camera')
    import donkeycar as dk
    from donkeycar.parts.camera import PiCamera
    car=dk.vehicle.Vehicle();cam=PiCamera(image_w=320,image_h=240,image_d=3)
    try:
        time.sleep(2);configure_camera(cam);preview=DualPreview(args,settings,rules)
    except BaseException:
        cam.shutdown();raise
    car.add(cam,outputs=['cam/image_array'],threaded=True);car.add(preview,inputs=['cam/image_array'],outputs=[])
    car.start(rate_hz=20)


if __name__=='__main__':
    def stop(_signum,_frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    try:main()
    except KeyboardInterrupt:pass
    except (OSError,ValueError,RuntimeError,ImportError,cv2.error) as exc:
        print('ERROR:',exc,file=sys.stderr);sys.exit(1)
