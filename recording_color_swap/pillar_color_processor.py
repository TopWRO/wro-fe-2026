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
    # Green-only strong-seed brightness; tall green faces against the dark venue wall measured V 53-66 (2026-12-07).
    green_v_min: int = 55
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

MODELS = json.loads('{"red":{"features":["log_area","box_ratio"],"classes":["low","stand","tall"],"mean":[-4.735216292941477,0.5633283238394251],"scale":[1.0090777498003087,0.2600185289574699],"support_vectors":[[1.3900804315678945,1.4769712905921855],[0.8531407903851044,3.1974971999085025],[1.6096250547386264,2.7784086855995302],[1.633657505195333,2.9570355532603068],[-1.9114247122240182,0.26922721326423665],[-0.13074077672835088,0.3085778320443016],[1.0578631827064915,2.967251962573523],[-1.1328221222723807,0.0957892130921789],[-0.7606355762041387,0.21428971016641557],[0.2660334447624364,-0.10741554737845543],[1.856262378062173,0.534022443708303],[-1.1656243007297837,-0.8287956929336837],[-1.2144521031627808,-0.7457809858576754],[0.5711484667022522,-0.4743055821315511],[-0.5736420515557406,-0.756337088596196],[-0.7862940687611947,-0.7252072457037719],[2.041486810225983,0.5646386005837718],[-0.9793999394576688,-0.31783064590674337],[1.575149314714395,0.22545658644407227],[-1.1561409373139873,-0.24355311943858987],[2.078797437438344,3.187575443931393],[2.018752020451409,3.431398126392083],[-0.7701798289268527,-0.7077116150088161],[-1.281752373761008,-0.7825077691453036],[-0.08486794355205798,-0.6190381392232467],[1.1013656006829462,2.9446192793050425],[-0.2652291766077368,-0.6395558450373677],[0.041238909117372505,-0.6053751374110926],[0.3365007969494799,-0.5074859644749827],[0.7358735376370564,-0.37345423561501123],[1.4598491298203882,0.7298357412724203],[-0.14424700165334056,-0.648382568773542],[0.6123957092453126,-0.41157664254661946],[-0.23310612296722577,-0.6708730937365949],[-0.3619892821429532,-0.6597632858018896],[-0.13074077672835088,-0.6473012449590341],[0.2626569375286895,-0.566194657135469],[0.44446509514323956,-0.4989137015982644],[1.521235264223881,4.9431513743113165],[0.48491985150699174,3.317510941172277],[-0.6302862634128147,5.26003131508188],[1.578143286521596,0.23038507585041368],[0.7330721112784707,-0.4042941100625293],[0.3002665101481448,-0.5346406725099171],[-0.03796626126953897,-0.6281410963067943],[-0.04871311701606035,-0.6281410963067943],[-0.6757270676572804,-0.756337088596196],[-0.6728251507537838,-0.756337088596196],[-0.6728251507537838,-0.7077110225553884],[-0.7356246862158724,-0.7929645149645963],[-0.7418184808431033,-0.7929645149645963],[-0.8500354066316285,-0.7420930894529291],[-0.5350767217212702,-0.740822842570348],[-0.4097054704219152,-0.6962308073843171],[0.3270375576879429,-0.5299493625246436],[-0.5841847458200439,-0.8543686514607907],[-0.3493648577317016,-0.8507961730068444],[-0.6165029547937472,-0.883020834145685],[-0.6192443228334622,-0.8444718332951594],[2.6782661871141937,0.6429085293711015],[-0.6992534880027603,-0.7325293110835367],[-0.5632103350808988,-0.6891121356433615],[-0.10426831347298025,-0.6943862154178315],[0.5375518962869494,-0.6440476756487634],[-0.45284876517799794,-0.8628064229795714],[-1.023810804525956,-0.935811477801358],[-0.9444881679011998,-0.8260706235300921],[-0.21104204465234297,-0.8022057154107449],[-0.8093034851382797,-0.8863877794549624],[-1.0703056556878576,-0.8365549204326669],[1.2797065620758645,-0.12494417965085297],[1.3024709009703515,-0.2082228763729692],[-0.25757659870138777,-0.7760121351825197],[-0.8159769373897798,-0.8529938920919616],[-0.5606194736982275,-0.8455003143803361],[0.2904491098489584,-0.6707745669611643],[1.6084659857007508,0.5371041821837327],[0.3894755904904666,-0.6980661830101043],[0.25586921294856646,-0.7306021424438],[0.1455106146919371,-0.7306973608566365],[-0.01980995651381323,-0.7713789960531383],[-0.0049297382918112856,-0.7591684256709954],[0.5115852426775424,-0.661272792817427],[-0.6933193150950658,-0.8018259890859835],[-0.45284876517799794,-0.8076705580307679],[-0.25567265207460493,-0.7859207791245193],[-0.012341918802948285,-0.78361185773428],[0.9098885500103535,-0.23746981636159195],[1.0704172385374506,-0.18895835799439525],[-0.9873280130562188,-0.4205098913498547],[0.9888048987246372,-0.3050283226471758]],"dual_coef":[[2.668553522087248,10.0,10.0,10.0,4.906054132047233,10.0,3.984776061565432,10.0,0.31811491039456063,-1.0165464935476967,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-8.918070785185972,-0.0,-10.0,-10.0,-3.7725610118160344,-0.0,-0.0,-0.0,-10.0,-0.0,-0.0,-0.0,-0.0,-8.170320335544766,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-10.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-5.997740621165294,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-10.0,-0.0],[4.520859366265328,0.0,0.0,0.0,0.0,3.0422027988479474,0.0,8.434678456052021,0.0,0.0,8.599005595605313,10.0,8.598896533479344,10.0,10.0,10.0,10.0,0.0,10.0,0.0,0.0,0.0,10.0,10.0,10.0,0.0,5.379258226950063,10.0,10.0,10.0,0.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,0.8635611535361388,0.0,0.9380821030725401,0.5749773449433799,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0,-10.0,-7.003260797376197,-10.0,-10.0,-6.868518381601258,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-1.082001778609327,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0]],"intercept":[-1.828263412927441,-0.04094048307334042,-0.3230979185019509],"n_support":[9,46,36],"gamma":0.2,"area_range":[0.0008984375,0.19326822916666667],"training_samples":723,"selection":{"scope":"pooled","C":10,"gamma":0.2,"stand_weight":1.0,"bottom_row_training_jitter_px":0,"venue_weight":1,"includes_top_clipped_frames":true,"training_frames_by_session":{"s1115_red_tall":35,"s1115_red_stand":34,"s1115_red_low":24,"s1115_green_tall":46,"s1115_green_stand":43,"s1115_green_low":43,"s1122_red_low":29,"s1122_red_stand":22,"s1122_red_tall":23,"s1122_green_low":43,"s1122_green_stand":45,"s1122_green_tall":31,"s1207_red_stand":42,"s1207_red_low":50,"s1207_red_tall":60,"s1207_green_stand":91,"s1207_green_tall":36,"s1207_green_low":26},"training_filter":"largest target; fill>=0.35; box_ratio and full_box_ratio <=2.5","green_strong_v_min":55},"default_margin":0.15,"calibration_date":"2026-12-08","parking_board":{"blue_red_percent":37,"red_core_blue_percent":34,"blue_green_excess_percent":10,"calibration_date":"2026-11-29"}},"green":{"features":["log_area","full_box_ratio","bottom_y"],"classes":["low","stand","tall"],"mean":[-4.681382109122474,0.5970171275059821,0.3127071823204424],"scale":[1.086965815283227,0.2481275445944956,0.16252868990279357],"support_vectors":[[-0.9018951082261943,1.6240956768930908,-0.385822234572535],[0.22518397609441954,2.532864473347628,0.7934567393815414],[0.7753411155696162,1.1644101529763988,1.7676437178653437],[0.7753411155696162,1.1644101529763988,2.177827708805892],[0.953406394145487,2.8148320886387586,2.024008712203186],[-2.1467752459243674,0.4150400179931231,-1.4369187113576902],[-2.1467752459243674,0.4150400179931231,-1.0267347204171418],[0.826750697737475,2.803661962457946,1.126731232020737],[1.4447580801146487,2.049707271385191,2.7931036952167148],[1.4447580801146487,2.049707271385191,3.203287686157263],[-1.8821100021725938,0.15857368066390382,-1.3856457124901216],[0.47762323082995173,1.3920212918762556,0.5883647439112673],[-1.0758527012101353,1.6240956768930908,-1.052371219850926],[1.496252403417741,2.3210466917786037,3.8698366714356545],[0.07489356046608908,2.34377177300349,0.024361756368013233],[-2.033982073987873,1.1762973291926893,-1.411282211923906],[-2.033982073987873,1.1762973291926893,-1.0010982209833577],[0.13150855107793036,0.5572818460861918,0.9472757359842471],[-0.07630651600246101,0.37625517793343666,-0.05254774193333931],[0.41640030618690604,1.048355184353199,0.4858187461761302],[0.7669546205392876,1.988817352158095,0.9729122354180313],[0.986733297038053,1.7459499828551546,1.4600057246599327],[1.2199042921566974,2.7809085355365153,2.229100707673461],[1.2199042921566974,2.7809085355365153,2.6392846986140093],[-0.1708993879984978,0.31559394602083823,0.4858187461761302],[-0.905347240359322,0.012021625171645518,-0.6421872289103777],[-0.905347240359322,0.012021625171645518,-0.23200323796982925],[-1.0076739497611658,-0.4879248769849713,-0.7960062255130834],[-0.35655321530027284,-0.41659761587630106,-0.48836823230767207],[1.8456741736335995,3.2524531301907196,1.998372212769402],[1.8456741736335995,3.2524531301907196,2.40855620370995],[1.626852711759741,0.6658821367358616,1.9214627144680494],[0.9796290753731811,0.12441951850502418,1.1010947325869525],[-1.4699307816050915,-0.616512607074159,-1.4369187113576902],[1.8803112553354533,3.2644582533307687,1.9727357133356178],[1.824568477221305,0.4559255624281044,1.9727357133356178],[1.824568477221305,0.4559255624281044,2.177827708805892],[1.1260197808691188,-0.03863165411847963,0.562728244477483],[0.5794639861044586,-0.037202838838404965,0.4089092478747773],[0.41310579189091273,-0.10380369526598757,-0.30891273627118215],[0.41310579189091273,-0.10380369526598757,0.10127125466936611],[0.9273583652507507,-0.3263416751376168,0.742183740513973],[0.9273583652507507,-0.3263416751376168,0.5370917450436988],[0.9273583652507507,-0.3263416751376168,0.9472757359842471],[1.1834919361063416,-0.15392729437915162,1.0498217337193843],[1.1834919361063416,-0.15392729437915162,0.84472973824911],[1.1834919361063416,-0.15392729437915162,1.2549137291896586],[1.362701984454732,0.5792327054469758,3.3827431821937535],[1.362701984454732,0.5792327054469758,3.7929271731343017],[0.40064521133049497,3.487653228796044,3.5878351776640267],[0.40064521133049497,3.487653228796044,3.998019168604575],[-0.6346492396855192,6.315953199554468,3.4083796816275376],[-0.6346492396855192,6.315953199554468,3.818563672568086],[0.6310157716344714,-0.5422673006368561,0.4858187461761302],[0.6310157716344714,-0.5422673006368561,0.28072675070585607],[-0.08477276103222244,-0.8659840432365165,-0.4114587340063192],[-0.22211217083702123,-0.8560183689410933,-0.565277730609025],[-0.6768339191403868,-0.9760239589657907,-0.7447332266455148],[-0.6768339191403868,-0.9760239589657907,-0.9498252221157889],[-0.6768339191403868,-0.9760239589657907,-0.5396412311752407],[-0.6741399431772837,-0.9283550251080812,-0.7703697260792991],[-0.6741399431772837,-0.9283550251080812,-0.9754617215495732],[-0.6741399431772837,-0.9283550251080812,-0.7703697260792991],[-0.6741399431772837,-0.9283550251080812,-0.9754617215495732],[-0.8386519487330041,-0.9134284935906569,-1.1036442187184947],[0.8547413498122826,-0.12630273157181698,0.1269077541031503],[0.8951925672016833,-0.19232466318013597,0.3832727484409931],[0.8951925672016833,-0.19232466318013597,0.178180752970719],[1.0223055523566025,-0.04924111203034542,0.3576362490072089],[1.2331957599512056,-0.011806055605282235,0.6909107416464043],[0.4367279589218366,-0.5811000641411248,-0.20636673853604506],[0.4928804981536842,-0.574187197341806,-0.10382074080090802],[0.7946173219049721,-0.32599408002829133,0.4858187461761302],[0.7946173219049721,-0.32599408002829133,0.28072675070585607],[-0.6687755423573057,-1.050576503927508,-0.949825222115789],[-0.6687755423573057,-1.050576503927508,-0.7447332266455149],[-0.616784753439425,-1.039531531203474,-0.7960062255130834],[0.15365142823386752,-0.9258676902362699,-0.385822234572535],[0.14375303124616168,-0.9613056962526411,-0.30891273627118215],[2.4368242279544603,0.2312080867534964,2.4598292025775192],[2.794665480643428,0.5433026133342307,2.5111022014450874],[2.794665480643428,0.5433026133342307,2.9212861923856357],[-0.6502427000091604,-1.0998814408896136,-0.6934602277779464],[0.1827232299806118,-1.1787771230846444,-0.1550937396684767],[-0.8101473305708463,-1.3069481954563995,-1.1549172175860631],[-0.8101473305708463,-1.3069481954563995,-0.7447332266455149],[1.793262744765996,-0.34050467448158495,0.7934567393815414],[0.5472294335102326,-0.8086493469658943,-0.565277730609025],[1.138480361429537,-0.20828881534353916,0.7678202399477572],[1.138480361429537,-0.20828881534353916,0.562728244477483],[1.138480361429537,-0.20828881534353916,0.9729122354180313],[1.1596134895779644,-0.23528424781823837,0.6652742422126201],[1.1596134895779644,-0.23528424781823837,0.8703662376828942],[2.2032099428128777,0.21963703711901142,1.485642224093717],[2.2032099428128777,0.21963703711901142,1.8958262150342653],[-0.5699745218493476,-0.9745618735249411,-0.9754617215495732],[-0.5699745218493476,-0.9745618735249411,-1.1805537170198472],[-0.5699745218493476,-0.9745618735249411,-0.7703697260792991],[1.188123077634911,-0.9829726182124418,0.25509025127207186],[1.188123077634911,-0.9829726182124418,0.6652742422126201],[1.4880814509309366,-0.4348486411846792,1.5881882218288537],[1.8183203257790679,-0.2658925555135702,2.177827708805892],[1.4788015412526674,-0.354252577523608,1.6138247212626378],[0.7951621795661521,-0.38409338945232274,0.22945375183828737],[0.7951621795661521,-0.38409338945232274,0.024361756368013233],[0.7951621795661521,-0.38409338945232274,0.4345457473085615],[0.9441879589602442,-0.2161184732518703,0.5370917450436988],[0.9441879589602442,-0.2161184732518703,0.33199974957342476],[0.9441879589602442,-0.2161184732518703,0.742183740513973],[-0.9661066601942346,-0.4125686834826541,1.8958262150342653],[-0.9661066601942346,-0.4125686834826541,2.3060102059748133],[0.8684236662324243,-0.32179243105993455,0.3063632501396402],[0.8684236662324243,-0.32179243105993455,0.10127125466936611],[0.8684236662324243,-0.32179243105993455,0.5114552456099144]],"dual_coef":[[0.16752875101378617,0.1482139008613443,0.39842981387203324,1.0389875873194003,0.0,0.0,0.0,0.555998758549288,0.0,0.09347126017120903,1.0951379712026852,0.0,0.4949506383965061,0.9754956553616895,0.7268438793571254,0.38887292162698617,0.03790332311438917,1.1726752766345783,1.389892645856752,0.1642573998932444,0.09030991608167732,0.0,1.2162350045279042,0.8508525000203371,0.0,3.5427706052070613,0.0,-2.5865738748167555,-1.5341932237504505,-0.7334738621251332,-1.4824943197594926,-1.2457646757673493,-0.8797815137111021,-0.8808933589823201,-0.0,-0.0,-0.0,-0.0,-0.7391159459570574,-0.5677156041660385,-0.5235466804906413,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.516533295286293,-0.593559882736644,-0.8414496233967619,-0.3752144274240852,-0.5242888904263,-0.5242286302715722,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.0,-0.10272017038489144,-0.9517258151887921,-0.0,-0.3596020674720833,-0.10140952246106094,-0.4538510384584477,-0.21110960477751853,-0.47774087813191635,-0.0,-0.0,-0.0,-0.0,-0.0,-0.60934706569505,-0.0,-0.0,-0.7039784079208373,-0.16525100481605356,-0.019517461968844567,-0.3281219307642257,-0.0445423106904096,-0.6876634780999045,-0.0,-0.0,-0.35338830216830674,-0.0,-0.0,-0.0,-0.785810382351962,-0.7171755745025953,-0.5665956031023757,-0.0,-0.0,-0.0],[0.29684935265784007,0.14103243366719417,0.0,0.6555334253515911,0.22563019351465188,0.10820902686321719,0.06702986253226983,0.4608796477568398,0.2405380891210733,0.0,0.3761847635490466,0.15574634582701463,0.3893582756377838,0.7063226894918004,0.554831732490123,0.35423267049361135,0.11399811780483285,0.7783616921700216,0.5190600439906308,0.0,0.0,0.18852596137838082,0.010341951763514424,0.35427731199869705,0.06203784554008747,0.8595571349019171,0.021012050453136026,0.0,0.0,0.0,0.3035607483727712,0.0,0.0,0.0,0.3543039411826225,2.2728511621096072,1.5635298133826656,10.0,0.0,0.0,0.0,10.0,10.0,10.0,10.0,10.0,0.6569619778371442,0.0,0.5902542699275932,0.29854456823709397,0.35328510279457404,0.33052051046628883,0.3291648099970026,3.577066124356693,10.0,10.0,10.0,10.0,10.0,0.2786085214638208,1.588843256738704,10.0,9.995983316126416,10.0,2.7423615275546656,4.0722833961905565,10.0,10.0,9.24877345746886,10.0,2.47670674270161,10.0,10.0,10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-0.1352730750721359,-0.0,-1.3510633045198248,-4.673279637124665,-0.0,-0.0,-0.0,-0.0,-0.0,-10.0,-10.0,-10.0,-8.620120048552034,-10.0,-1.5243402558960173,-2.1814099326079286,-10.0,-7.9176728923788,-10.0,-0.0,-0.0,-0.0,-0.5332476541579267,-2.4870387489826107,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-1.1225127332239677,-0.48764496439277655,-10.0,-10.0,-10.0]],"intercept":[-0.03252931244178838,0.15710103821814272,0.3910228242761773],"n_support":[27,47,40],"gamma":1.0,"area_range":[0.0008984375,0.19326822916666667],"training_samples":362,"selection":{"scope":"color_specific","C":10,"gamma":1.0,"stand_weight":1.0,"bottom_row_training_jitter_px":8,"venue_weight":1,"includes_top_clipped_frames":false,"training_frames_by_session":{"s1115_green_tall":40,"s1115_green_stand":43,"s1115_green_low":43,"s1122_green_low":43,"s1122_green_stand":45,"s1122_green_tall":13,"s1207_green_stand":91,"s1207_green_tall":18,"s1207_green_low":26},"training_filter":"largest target; fill>=0.35; box_ratio and full_box_ratio <=2.5","green_strong_v_min":55},"default_margin":0.15,"calibration_date":"2026-12-08"}}')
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


# Optional venue calibration written by floor_line_tool.py. Without this file the
# processor behaves exactly as before.
FLOOR_LINES_PATH = Path(__file__).resolve().with_name('floor_lines.json')
FLOOR_LINE_MODE = 'component'


def load_floor_lines(path=None, quiet=False):
    """Return enabled floor-line HSV ranges as [(name, hsv_min, hsv_max, min_share)]."""
    path = FLOOR_LINES_PATH if path is None else Path(path).expanduser()
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as exc:
        print('WARNING: floor-line file ignored ({}): {}'.format(path, exc), file=sys.stderr)
        return []
    if not isinstance(data, dict) or not data.get('enabled', False):
        return []
    share = float(data.get('min_line_share', 0.5))
    lines = []
    for name, line in sorted((data.get('lines') or {}).items()):
        try:
            low = tuple(int(v) for v in line['hsv_min'])
            high = tuple(int(v) for v in line['hsv_max'])
        except (KeyError, TypeError, ValueError):
            print('WARNING: floor line {!r} ignored: needs hsv_min/hsv_max'.format(name), file=sys.stderr)
            continue
        if len(low) != 3 or len(high) != 3 or not (0 <= low[0] <= high[0] <= 179):
            print('WARNING: floor line {!r} ignored: bad HSV range'.format(name), file=sys.stderr)
            continue
        lines.append((name, low, high, share))
    if lines and not quiet:
        print('Floor-line exclusion ({}): {}'.format(path.name, ', '.join(
            '{} H{}-{} S>={} V>={}'.format(n, lo[0], hi[0], lo[1], lo[2]) for n, lo, hi, _ in lines)))
    return lines


def floor_line_mask(rgb, lines, hsv=None):
    """uint8 mask of pixels matching a calibrated floor-line color, or None."""
    if not lines:
        return None
    if hsv is None:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = np.zeros(rgb.shape[:2], np.uint8)
    for _, low, high, _ in lines:
        mask |= cv2.inRange(hsv, low, high)
    return mask


def drop_floor_line_components(selected, strong, line_mask, min_share):
    """Remove whole detected regions made mostly of floor-line color.

    Pillar regions are left untouched (their area/aspect features do not move);
    a line that merely touches a pillar stays part of that region as before.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(selected, connectivity=8)
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        roi = np.s_[y:y+h, x:x+w]
        component = labels[roi] == label
        if np.count_nonzero(line_mask[roi][component]) >= min_share * area:
            selected[roi][component] = 0
            strong[roi][component] = 0


def color_masks(rgb, settings, color, history=None, edge_history=None, board_mask=None,
                line_mask=None, line_share=0.5):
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
        strong=cv2.inRange(hsv,(35,settings.s_min,settings.green_v_min),(90,255,255))
        weak=cv2.inRange(hsv,(30,settings.weak_s_min,settings.weak_v_min),(94,255,255))
        plausible=(c[:,:,1]>c[:,:,0]*1.15)&(c[:,:,1]>c[:,:,2]*1.02)
    plausible &= ~board_pixels
    if line_mask is not None and FLOOR_LINE_MODE == 'pixel':
        plausible &= line_mask == 0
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
    if line_mask is not None and FLOOR_LINE_MODE == 'component':
        drop_floor_line_components(selected, strong, line_mask, line_share)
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


def extract_color(rgb,color,settings=None,history=None,edge_history=None,board_mask=None,line_mask=None,line_share=0.5):
    settings=settings or Settings()
    prepared=color_masks(rgb,settings,color,history,edge_history,board_mask=board_mask,line_mask=line_mask,line_share=line_share)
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


def process_frame(rgb,reference=None,settings=None,rules=None,tracker=None,models=None,board_mask=None,floor_lines=None):
    begin=time.perf_counter()
    if rgb.shape!=(240,320,3):raise ValueError('Expected native 320x240 RGB input; got {}'.format(rgb.shape))
    settings=settings or Settings();rules=rules or Rules()
    models=MODELS if models is None else models
    if board_mask is None:
        board_mask = parking_board_mask(rgb, models['red'].get('parking_board'))
    line_mask=floor_line_mask(rgb,floor_lines)
    line_share=floor_lines[0][3] if floor_lines else 0.5
    all_ds=[];masks={};weak_masks={};trackers=tracker
    for color in ['red','green']:
        tr=trackers[color] if trackers is not None else None
        hint=tr.hint(rgb.shape) if tr else None
        edge_hint=tr.hint(rgb.shape,locked_only=True) if tr else None
        prepared,ds=extract_color(rgb,color,settings,hint,edge_history=edge_hint,board_mask=board_mask,line_mask=line_mask,line_share=line_share)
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
    process_frame.last_floor_line_mask = line_mask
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

    def __init__(self, settings=None, rules=None, model_dir=None, floor_lines_path=None):
        self.settings = settings if settings is not None else Settings()
        # Optional floor_lines.json next to this file (see floor_line_tool.py).
        self.floor_lines = load_floor_lines(floor_lines_path)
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
            tracker=self.tracker, models=self.models, board_mask=board_mask,
            floor_lines=self.floor_lines)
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
        self.floor_lines=getattr(args,'floor_lines',None) or []
        self.show_debug=args.debug;self.started=self.last_print=time.monotonic();self.times=deque(maxlen=120)
        for name in [self.ORIGINAL,self.RESULT]:cv2.namedWindow(name,cv2.WINDOW_AUTOSIZE)
    def run(self,rgb):
        now=time.monotonic()
        if rgb is None:
            if now-self.started>10:raise RuntimeError('No image after 10 seconds')
            return
        out,mask,ds=process_frame(rgb,PALETTES,self.settings,self.rules,self.tracker,floor_lines=self.floor_lines)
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
    p.add_argument('--no-floor-lines',action='store_true',help='Ignore floor_lines.json for this run')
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
    args.floor_lines=[] if args.no_floor_lines else load_floor_lines()
    if not args.floor_lines:print('Floor-line exclusion: off')
    if args.image:
        # A still image has no temporal history. Keep single-photo diagnostics
        # instantaneous; the live preview and recording use confirmed tracks.
        rgb=read_rgb(args.image);out,mask,ds=process_frame(rgb,PALETTES,settings,rules,floor_lines=args.floor_lines)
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
