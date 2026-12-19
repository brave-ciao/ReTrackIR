import os


class EnvironmentSettings:
    def __init__(self):
        project_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "../../..")
        )
        self.workspace_dir = project_root
        self.tensorboard_dir = os.path.join(project_root, 'tensorboard')
        self.pretrained_networks = os.path.join(
            project_root, 'lib/models/ostrack/pretrained_models'
        )
        self.antiuav410_dir = os.environ.get(
            'ANTIUAV410_ROOT', os.path.join(project_root, 'data', 'Anti-UAV410')
        )
        self.antiuav300_dir = os.environ.get(
            'ANTIUAV300_ROOT', os.path.join(project_root, 'data', 'Anti-UAV')
        )
        self.cstantiuav_dir = os.environ.get(
            'CSTANTIUAV_ROOT', os.path.join(project_root, 'data', 'CST-AntiUAV')
        )
