add_falcor_executable(HRenderNew)

# Desktop migration modules; the application retains its own pass scheduler.
target_sources(HRenderNew PRIVATE
    App/HRenderApp.cpp
    App/HRenderApp.h
    Pipeline/ResourceManager.cpp
    Pipeline/ResourceManager.h
    Pipeline/RenderPass.cpp
    Pipeline/RenderPass.h
    Pipeline/RenderingPipeline.cpp
    Pipeline/RenderingPipeline.h
    Passes/DenoiseAndShade.cpp
    Passes/DenoiseAndShade.h
    Passes/VBufferPM.cpp
    Passes/VBufferPM.h
    Passes/SSPM.cpp
    Passes/SSPM.h
    Passes/CausticScanline.cpp
    Passes/CausticScanline.h
    Passes/StructuredCaustics.cpp
    Passes/StructuredCaustics.h
    Passes/SurfaceFluxField.cpp
    Passes/SurfaceFluxField.h
    Passes/PlanarGlobalAtlas.cpp
    Passes/PlanarGlobalAtlas.h
    Passes/AdaptiveSSPM.cpp
    Passes/AdaptiveSSPM.h
    Passes/AdaptiveSSPMV6.cpp
    Passes/AdaptiveSSPMV6.h
    Passes/QualitySSPM.cpp
    Passes/QualitySSPM.h
    Passes/RealtimeSSPM.cpp
    Passes/RealtimeSSPM.h
    Passes/FixedBudgetDensity.cpp
    Passes/FixedBudgetDensity.h
    Passes/ReceiverPatches.cpp
    Passes/ReceiverPatches.h
    Passes/RTPM.cpp
    Passes/RTPM.h
    Passes/FalcorGraphPass.cpp
    Passes/FalcorGraphPass.h
    Passes/SSPMGameGI.cpp
    Passes/SSPMGameGI.h
    Passes/PhotonAccelerationStructure.cpp
    Passes/PhotonAccelerationStructure.h
    Shaders/PhotonAsProbe.rt.slang
    Shaders/FinalShading.cs.slang
    Shaders/PrepareNRD.cs.slang
    Shaders/DesktopPreview.3d.slang
    Shaders/DisplayToneMap.ps.slang
    Shaders/ResourceProbe.cs.slang
    Shaders/MaterialProbe.cs.slang
    Shaders/LegacySampling.slang
    Shaders/TransportSampling.slang
    Shaders/TransportProbe.cs.slang
)
file(GLOB_RECURSE hrender_photon_shaders CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/VBufferPM/*.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/SSPM/*.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/SSPM/*.slangh"
    "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/SSPMAdaptive/*.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/SSPMAdaptiveV6/*.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/SSPMAdaptiveV6/*.slangh"
    "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/VBufferPMV6/*.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/SSPMQuality/*.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/SSPMQuality/*.slangh"
    "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/SSPMRealtime/*.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/SSPMRealtime/*.slangh"
    "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/SSPMGameGI/*.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/SSPMGameGI/*.slangh"
    "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/RTPM/*.slang")
target_sources(HRenderNew PRIVATE ${hrender_photon_shaders})
target_include_directories(HRenderNew PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(HRenderNew PRIVATE args)
target_compile_features(HRenderNew PRIVATE cxx_std_17)
add_dependencies(HRenderNew FalcorPython PythonImporter PBRTImporter AssimpImporter falcor-copy-files)
# SampleApp loads the generated plugin manifest during construction.
get_property(hrender_plugins GLOBAL PROPERTY FALCOR_PLUGIN_TARGETS)
add_dependencies(HRenderNew ${hrender_plugins})
target_copy_shaders(HRenderNew HRender)
set_target_properties(HRenderNew PROPERTIES FOLDER "HRender")

add_custom_command(TARGET HRenderNew POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/data/HRender $<TARGET_FILE_DIR:HRenderNew>/data/HRender
    COMMENT "Deploying HRender desktop assets"
)

if(WIN32)
    add_executable(HRenderEncodeMp4 Tools/HRenderEncodeMp4.cpp)
    target_compile_features(HRenderEncodeMp4 PRIVATE cxx_std_17)
    target_link_libraries(HRenderEncodeMp4 PRIVATE mfplat mfreadwrite mfuuid ole32)
    set_target_properties(HRenderEncodeMp4 PROPERTIES
        FOLDER "HRender"
        RUNTIME_OUTPUT_DIRECTORY "${FALCOR_OUTPUT_DIRECTORY}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${FALCOR_OUTPUT_DIRECTORY}"
        RUNTIME_OUTPUT_DIRECTORY_DEBUG "${FALCOR_OUTPUT_DIRECTORY}"
    )
    add_dependencies(HRenderNew HRenderEncodeMp4)
endif()
