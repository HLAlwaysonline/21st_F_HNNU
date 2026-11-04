#!/usr/bin/env python3
"""Receive-only BLE6A20 diagnostics. Never transmits bytes or motor commands."""
import argparse
import csv
import json
import math
import signal
import time
from pathlib import Path
import serial

FIELDS = 'kind seq sample_ns tx_ns status read_mask mode_before mode_after left_period right_period left_sdk right_sdk left_mps right_mps gyro_raw z_dps imu_result imu_ns vision_ns frame vision_valid deviation period_ok period_us imu_read_us encoder_us step_us left_target right_target target_yaw left_calculated_pwm right_calculated_pwm left_output_pwm right_output_pwm error'.split()
FLOATS = set('left_sdk right_sdk left_mps right_mps z_dps deviation left_target right_target target_yaw'.split())
STATUS = {0:'ready',1:'config',2:'direction',3:'vision',4:'imu',5:'encoder',6:'period',7:'vision_grace',8:'control_io'}

def parse(line):
    row = next(csv.reader([line]))
    if len(row) != len(FIELDS)+1 or row[0] != 'DIAG1' or row[1] not in ('N','B','F'):
        return None
    out = dict(zip(FIELDS,row[1:]))
    for key in FIELDS:
        if key in ('kind','error'):
            continue
        value = float(out[key]) if key in FLOATS else int(out[key])
        out[key] = value if not isinstance(value,float) or math.isfinite(value) else None
    out['status_name'] = STATUS.get(out['status'],'unknown')
    out['event_name'] = 'imu_read_error' if out['imu_result'] == 2 else out['status_name']
    out['host_time'] = time.time()
    out['host_monotonic'] = time.monotonic()
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--port',default='/dev/serial/by-id/usb-SEEKFREE_BLE6A20_D70575506C54-if00')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--seconds',type=float,default=1200)
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    running=True
    def stop(*_):
        nonlocal running
        running=False
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    link=serial.Serial();link.port=args.port;link.baudrate=115200;link.timeout=.2;link.exclusive=True
    link.dtr=False;link.rts=False;link.open()
    start=time.monotonic();last_report=start;last_packet=start;count=0;bad=0;pending=b''
    print('RECEIVER_READY '+str(args.output),flush=True)
    with link, (args.output/'uart.raw').open('ab',buffering=0) as raw, (args.output/'samples.jsonl').open('a',buffering=1) as records:
        while running and time.monotonic()-start<args.seconds:
            data=link.read(link.in_waiting or 1)
            if data:
                raw.write(data);pending+=data
                if len(pending)>65536:pending=pending[-32768:];bad+=1
                while b'\n' in pending:
                    packet,pending=pending.split(b'\n',1);text=packet.decode('utf-8',errors='replace').strip()
                    if 'DIAG1,LINK,' in text:print('WIRELESS_LINK_OK '+text,flush=True)
                    begin=text.find('DIAG1,')
                    if begin<0:continue
                    try: record=parse(text[begin:])
                    except (ValueError,csv.Error):bad+=1;continue
                    if record is None:continue
                    count+=1;last_packet=time.monotonic();records.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
                    if record['kind']=='F':print('FAULT '+json.dumps(record,ensure_ascii=False,allow_nan=False),flush=True)
            now=time.monotonic()
            if now-last_report>=10:
                print(f'RECEIVING packets={count} invalid={bad} last_age={now-last_packet:.1f}s',flush=True);last_report=now
    print(f'RECEIVER_STOP packets={count} invalid={bad}',flush=True)
if __name__=='__main__':main()
