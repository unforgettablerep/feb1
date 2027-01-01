"""Public series for the training of the updater.  None of them is part of a benchmark that the report uses: everything that overlaps with ETT, Weather, Exchange,
Solar, PEMS, Electricity or Traffic was left out of the two collections of collections.

    python corpora.py FOLDER            downloads the first file (or two) of every collection, about 4 GB
"""
import argparse
import glob
import io
import json
import os
import shutil
import urllib.request
import warnings

import numpy as np

HUB = 'https://huggingface.co/datasets/Salesforce/GiftEvalPretrain/', 'https://huggingface.co/datasets/autogluon/chronos_datasets/'
TWO = '''elecdemand gfc14_load elf sceaux pdb borealis smart spain covid19_energy HZMETRO gfc17_load oikolab_weather bdg-2_panther uber_tlc_hourly
australian_electricity_demand ideal bdg-2_bear bdg-2_fox hog bull pedestrian_counts gfc12_load beijing_air_quality bdg-2_rat SHMETRO BEIJING_SUBWAY_30MIN
LOS_LOOP wind_power solar_power lcl'''.split()
ONE = '''kdd2022 china_air_quality residential_pv_power residential_load_power wind_farms_with_missing azure_vm_traces_2017 borg_cluster_data_2011
alibaba_cluster_trace_2018 wiki-rolling_nips subseasonal'''.split()
CHRONOS = 'm4_hourly monash_kdd_cup_2018 taxi_1h monash_temperature_rain monash_saugeenday m4_daily m5'.split()
NAMES = TWO + ONE + CHRONOS
# calls per collection in the training of the updater, 400 if not named
ROWS = dict.fromkeys('elecdemand gfc14_load elf sceaux pdb spain covid19_energy monash_saugeenday'.split(), 200) | dict.fromkeys(
    '''borealis smart gfc17_load bdg-2_panther australian_electricity_demand ideal bdg-2_bear bdg-2_fox hog bull gfc12_load bdg-2_rat HZMETRO wind_power solar_power taxi_1h
    monash_temperature_rain'''.split(), 300)
# recorded every few seconds or minutes: means over so many readings
MEAN = dict(solar_power=(75, 150, 225), wind_power=(75, 150, 225), wind_farms_with_missing=(10,), residential_pv_power=(15,), residential_load_power=(15,))
CLOSED = 'HZMETRO', 'SHMETRO', 'BEIJING_SUBWAY_30MIN'                              # nothing is recorded at night


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'research-client/1.0'}), timeout=100)


def download(folder):
    for name in NAMES:
        hub, end = (HUB[1], '.parquet') if name in CHRONOS else (HUB[0], '.arrow')
        listing = json.load(get(hub.replace('/datasets/', '/api/datasets/') + f'tree/main/{name}?recursive=true'))
        os.makedirs(f'{folder}/{name}', exist_ok=True)
        for i, path in enumerate([f['path'] for f in listing if f['path'].endswith(end)][:2 if name in TWO else 1]):
            with get(hub + 'resolve/main/' + path) as r, open(f'{folder}/{name}/{i}{end}', 'wb') as out:
                shutil.copyfileobj(r, out, 1 << 22)
        print(name, flush=True)


def series(folder, name, most=1500):
    """the first `most` series of a collection"""
    import pyarrow as pa
    import pyarrow.parquet as pq
    out = []
    for path in sorted(glob.glob(f'{folder}/{name}/*')):
        if path.endswith('.parquet'):
            batches = pq.read_table(path).to_batches(max_chunksize=200)
        else:
            batches = pa.ipc.open_stream(pa.memory_map(path) if os.path.getsize(path) > 6e7 else io.BytesIO(open(path, 'rb').read()))
        for b in batches:
            column = b.column('target' if 'target' in b.schema.names else 'T1')
            for i in range(len(column)):
                v = column[i].as_py()
                for w in (v if v and isinstance(v[0], list) else [v] if v else []):
                    out.append(np.asarray(w, 'float32'))
                if len(out) >= most:
                    break
            if len(out) >= most:
                break
        if len(out) >= most:
            break
    if name in MEAN:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = [np.nanmean(v[:len(v) // k * k].reshape(-1, k), 1) for v in out for k in MEAN[name]]
    return [np.nan_to_num(v) for v in out] if name in CLOSED else out


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('folder')
    download(a.parse_args().folder)
