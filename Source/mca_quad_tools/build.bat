@ECHO OFF
SET "BLENDER_EXE=C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
"%BLENDER_EXE%" --factory-startup --command extension build
