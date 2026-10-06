PLACEHOLDER. HK-3 / the organiser drops the PRIVATE hidden-test labels here before bundling:
  reference.csv   image_id,point_id,x,y,label   (label = a class name from classes.json)
  classes.json    a copy of the T1 class file (t1_classes.json); T4 also needs train_image_ids.txt (one id per line)
Never commit or upload the filled files to any public location. The scoring program refuses to run
while reference.csv is header-only or classes.json has no classes.
