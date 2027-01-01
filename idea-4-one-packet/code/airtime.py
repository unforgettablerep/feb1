"""Packets and time on the air for one forecast: the readings of the window against one packet of this folder.  Computed from data sheets, not measured.

Time on the air: LoRa modem, Semtech SX1276 data sheet, section 4.1.1.7; 125 kHz, coding rate 4/5, preamble of 8 symbols, header, CRC, low data rate
optimization for SF11 and SF12.  LoRaWAN adds 13 bytes to every payload (header, address, counters, port, integrity code) and limits the payload by region
and data rate (RP002-1.0.3, tables 12 and 20).  The energy of the transmitter is proportional to this time; the rest of the energy depends on the hardware.

    python airtime.py
"""
import math

MODES = (('US915 DR0, SF10', 10, 11), ('US915 DR1, SF9', 9, 53), ('EU868 DR0, SF12', 12, 51), ('EU868 DR3, SF9', 9, 115), ('EU868 DR5, SF7', 7, 222))


def seconds(payload, sf, bandwidth=125e3, overhead=13, preamble=8, coding=1):
    symbol, slow = 2 ** sf / bandwidth, sf >= 11
    n = 8 + max(math.ceil((8 * (payload + overhead) - 4 * sf + 28 + 16) / (4 * (sf - 2 * slow))) * (coding + 4), 0)
    return (preamble + 4.25 + n) * symbol


def send(payload, sf, most):
    """-> packets, seconds for a payload that may have to be split"""
    parts = [most] * (payload // most) + ([payload % most] if payload % most else [])
    return len(parts), sum(seconds(p, sf) for p in parts)


if __name__ == '__main__':
    print('| mode | largest payload | 96 readings, 192 bytes | 24 readings, 48 bytes | one packet, 11 bytes | time saved against 96 / 24 readings |\n|---|---|---|---|---|---|')
    for name, sf, most in MODES:
        row = [send(p, sf, most) for p in (192, 48, 11)]
        print(f'| {name} | {most} bytes | ' + ' | '.join(f'{n} packet{"s" * (n > 1)}, {t:.2f} s' for n, t in row) + f' | {row[0][1] / row[2][1]:.1f} / {row[1][1] / row[2][1]:.1f} times |')
