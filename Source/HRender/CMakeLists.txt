add_falcor_executable(HRenderNew)

target_sources(HRenderNew PRIVATE
    App/HRenderApp.cpp
    App/HRenderApp.h
    Passes/DenoiseAndShade.cpp
    Passes/DenoiseAndShade.h
    Passes/PhotonAccelerationStructure.cpp
    Passes/PhotonAccelerationStructure.h
    Passes/RTPM.cpp
    Passes/RTPM.h
    Passes/SSPM.cpp
    Passes/SSPM.h
    Passes/VBufferPM.cpp
    Passes/VBufferPM.h
    Pipeline/RenderPass.cpp
    Pipeline/RenderPass.h
    Pipeline/RenderingPipeline.cpp
    Pipeline/RenderingPipeline.h
    Pipeline/ResourceManager.cpp
    Pipeline/ResourceManager.h
    Shaders/DesktopPreview.3d.slang
    Shaders/FinalShading.cs.slang
    Shaders/LegacySampling.slang
    Shaders/MaterialProbe.cs.slang
    Shaders/PhotonAsProbe.rt.slang
    Shaders/PrepareNRD.cs.slang
    Shaders/RTPM/Collect.rt.slang
    Shaders/RTPM/Generate.rt.slang
    Shaders/RTPM/PostProcess.cs.slang
    Shaders/ResourceProbe.cs.slang
    Shaders/SSPM/Bilateral.cs.slang
    Shaders/SSPM/Generate.rt.slang
    Shaders/SSPM/PostProcess.cs.slang
    Shaders/SSPM/ResolveFlux.cs.slang
    Shaders/SSPM/Splat.cs.slang
    Shaders/VBufferPM/VBufferPM.rt.slang
)
target_include_directories(HRenderNew PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(HRenderNew PRIVATE args)
target_compile_features(HRenderNew PRIVATE cxx_std_17)
add_dependencies(HRenderNew FalcorPython PythonImporter PBRTImporter AssimpImporter falcor-copy-files)
get_property(hrender_plugins GLOBAL PROPERTY FALCOR_PLUGIN_TARGETS)
add_dependencies(HRenderNew ${hrender_plugins})
target_copy_shaders(HRenderNew HRender)
set_target_properties(HRenderNew PROPERTIES FOLDER "HRender")
add_custom_command(TARGET HRenderNew POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/data/HRender $<TARGET_FILE_DIR:HRenderNew>/data/HRender
)
