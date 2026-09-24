from collections import OrderedDict
import csv
from genericpath import exists
import os

from utils.print_progress import progress_bar

keys = ['T Loss', 'T Top-1', 'V Loss', 'V Top-1', 'ParameterScale']

class Logger_dict():
    def __init__(self, logger, save_path, resume=False):
        self.dict = OrderedDict()
        self.logger = logger
        self.savepath = save_path
        log_path = os.path.join(self.savepath, 'log.csv')

        if not resume:
            open(log_path, 'w').close()

        if not os.path.exists(log_path) or os.path.getsize(log_path) == 0:
            self.write_csv(keys)
                
    def update(self, key, value):
        self.dict[key] = value
        
    def write_csv(self, x):
        with open(os.path.join(self.savepath, 'log.csv'), "a") as outfile:
            csvwriter = outfile
            csvwriter = csv.writer(outfile)
            csvwriter.writerow(x)
        
    def print(self):
        i = 0
        values = []
        for key, value in self.dict.items():
            print(f'{key}' +'\t'+ f'{value}')
            i += 1
            values.append(value)
        self.write_csv(values)
        print()
            
