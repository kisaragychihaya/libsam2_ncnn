@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set ROOT=C:\Users\chen\Desktop\autosetup\libsam2_ncnn\native
set NCNN=%ROOT%\third_party\ncnn-installVulkan
cl /O2 /std:c++17 /MD /EHsc /I%ROOT%\include /I%NCNN%\include\ncnn /I%NCNN%\include /DSAM2_VULKAN=1 /DSAM2_NCNN_BUILD=1 /D_CRT_SECURE_NO_WARNINGS /Fe:t_ip_overwrite.exe %ROOT%\test\test_ip_overwrite.cpp %ROOT%\src\sam2_vulkan_layers.cpp /link %NCNN%\lib\ncnn.lib %NCNN%\lib\glslang.lib %NCNN%\lib\MachineIndependent.lib %NCNN%\lib\OSDependent.lib %NCNN%\lib\GenericCodeGen.lib %NCNN%\lib\SPIRV.lib %NCNN%\lib\glslang-default-resource-limits.lib "%VULKAN_SDK%\Lib\vulkan-1.lib" Ws2_32.lib
