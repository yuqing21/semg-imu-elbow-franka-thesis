from glob import glob
from setuptools import setup,find_packages
setup(name='semg_gazebo_realtime',version='0.1.0',packages=find_packages(),
      data_files=[('share/ament_index/resource_index/packages',['resource/semg_gazebo_realtime']),
                  ('share/semg_gazebo_realtime',['package.xml']),
                  ('share/semg_gazebo_realtime/config',glob('config/*')),
                  ('share/semg_gazebo_realtime/launch',glob('launch/*.launch.py'))],
      install_requires=['setuptools'],zip_safe=True,maintainer='Thesis project',
      maintainer_email='maintainer@example.invalid',license='UNLICENSED',
      entry_points={'console_scripts':['bridge=semg_gazebo_realtime.node:main']})
