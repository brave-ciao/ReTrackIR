from collections import namedtuple
import importlib
from lib.test.evaluation.data import SequenceList

DatasetInfo = namedtuple('DatasetInfo', ['module', 'class_name', 'kwargs'])

pt = "lib.test.evaluation.%sdataset"

dataset_dict = dict(
    antiuav410 = DatasetInfo(module=pt % "antiuav410", class_name="AntiUAV410Dataset", kwargs=dict()),
    antiuav300=DatasetInfo(module=pt % "antiuav300", class_name="AntiUAV300Dataset", kwargs=dict(split="test")),
    antiuav300_test=DatasetInfo(module=pt % "antiuav300", class_name="AntiUAV300Dataset", kwargs=dict(split="test")),
    antiuav300_val=DatasetInfo(module=pt % "antiuav300", class_name="AntiUAV300Dataset", kwargs=dict(split="val")),
    antiuav300_train=DatasetInfo(module=pt % "antiuav300", class_name="AntiUAV300Dataset", kwargs=dict(split="train")),
    cstantiuav=DatasetInfo(module=pt % "cstantiuav", class_name="CSTAntiUAVDataset", kwargs=dict(split="test")),
    cstantiuav_train=DatasetInfo(module=pt % "cstantiuav", class_name="CSTAntiUAVDataset", kwargs=dict(split="train")),
    cstantiuav_val=DatasetInfo(module=pt % "cstantiuav", class_name="CSTAntiUAVDataset", kwargs=dict(split="val")),
    cstantiuav_test=DatasetInfo(module=pt % "cstantiuav", class_name="CSTAntiUAVDataset", kwargs=dict(split="test")),

)


def load_dataset(name: str):
    name = name.lower()
    dset_info = dataset_dict.get(name)
    if dset_info is None:
        raise ValueError('Unknown dataset \'%s\'' % name)

    m = importlib.import_module(dset_info.module)
    dataset = getattr(m, dset_info.class_name)(**dset_info.kwargs)
    return dataset.get_sequence_list()


def get_dataset(*args):
    dset = SequenceList()
    for name in args:
        dset.extend(load_dataset(name))
    return dset
