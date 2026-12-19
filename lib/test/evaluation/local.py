import os

from lib.test.evaluation.environment import EnvSettings

def local_env_settings():
    settings = EnvSettings()
    project_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../..")
    )


    settings.antiuav410_path = os.environ.get(
        "ANTIUAV410_ROOT", os.path.join(project_root, "data", "Anti-UAV410")
    )
    settings.antiuav300_path = os.environ.get(
        "ANTIUAV300_ROOT", os.path.join(project_root, "data", "Anti-UAV")
    )
    settings.prj_dir = project_root
    settings.result_plot_path = os.path.join(project_root, 'output/test/result_plots')
    settings.results_path = os.path.join(project_root, 'output/test/tracking_results')
    settings.save_dir = os.path.join(project_root, 'output')
    settings.segmentation_path = os.path.join(project_root, 'output/test/segmentation_results')
    settings.cstantiuav_path = os.environ.get(
        "CSTANTIUAV_ROOT", os.path.join(project_root, "data", "CST-AntiUAV")
    )

    return settings
