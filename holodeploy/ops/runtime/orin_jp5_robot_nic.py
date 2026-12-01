#!/usr/bin/env python3
"""Resolve G1 PC2's configured control IP; never change network settings."""
import argparse
import ipaddress
import json
import os
import subprocess

def select_nic(interfaces, requested=None, *, control_ip):
    candidates = [item['ifname'] for item in interfaces
                  if item.get('operstate') == 'UP'
                  and {'UP', 'LOWER_UP'}.issubset(item.get('flags', []))
                  and any(addr.get('family') == 'inet' and addr.get('local') == control_ip
                          for addr in item.get('addr_info', []))]
    if requested:
        if requested not in candidates:
            raise ValueError(f'configured UNITREE_NIC={requested} must be linked and own {control_ip}; '
                             f'eligible interfaces={candidates}')
        return requested
    if len(candidates) != 1:
        raise ValueError(f'expected one linked G1 control interface with {control_ip}, found {candidates}')
    return candidates[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nic', default=os.environ.get('UNITREE_NIC'))
    parser.add_argument('--control-ip', default=os.environ.get('HOLODEPLOY_ROBOT_CONTROL_IP'),
                        type=ipaddress.IPv4Address)
    args = parser.parse_args()
    if args.control_ip is None:
        parser.error('set HOLODEPLOY_ROBOT_CONTROL_IP to the local robot control IPv4 address')
    interfaces = json.loads(subprocess.check_output(['ip', '-j', '-4', 'addr', 'show'], text=True))
    print(select_nic(interfaces, args.nic, control_ip=str(args.control_ip)))


if __name__ == '__main__':
    main()
