# Source tests remain available when workbench installation is disabled.
function(eonopt_python_test name script)
  add_test(NAME ${name} COMMAND ${Python3_EXECUTABLE}
           "${CMAKE_CURRENT_SOURCE_DIR}/tests/${script}.py" ${ARGN})
endfunction()

eonopt_python_test(runner test_runner)
eonopt_python_test(solver_adapter test_solver_adapter)

eonopt_python_test(cli test_cli $<TARGET_FILE:eonopt_cli>)
eonopt_python_test(design_receipts test_design_receipts $<TARGET_FILE:eonopt_cli>)
eonopt_python_test(response_collection test_collect_design_responses $<TARGET_FILE:eonopt_cli>)
eonopt_python_test(sensitivity_batches test_sensitivity_batches $<TARGET_FILE:eonopt_cli>)
eonopt_python_test(local_sensitivity test_local_sensitivity)
eonopt_python_test(slurm_sensitivity test_slurm_sensitivity --cli $<TARGET_FILE:eonopt_cli>)
eonopt_python_test(sensitivity_delivery test_sensitivity_delivery $<TARGET_FILE:eonopt_cli>)
eonopt_python_test(sensitivity_audit test_sensitivity_audit $<TARGET_FILE:eonopt_cli>)
add_test(NAME sensitivity_sampling_core
  COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/tools"
  ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_sampling_core.py)
eonopt_python_test(sensitivity_sampling_delivery test_sensitivity_uncertainty $<TARGET_FILE:eonopt_cli>)
add_test(NAME sensitivity_growth_core
  COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/tools"
  ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_growth_core.py)
eonopt_python_test(sensitivity_extension test_sensitivity_extension $<TARGET_FILE:eonopt_cli>)
add_test(NAME sensitivity_multifidelity_core
  COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/tools"
  ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_multifidelity_core.py)
eonopt_python_test(sensitivity_fidelity_report test_fidelity_report $<TARGET_FILE:eonopt_cli>)
eonopt_python_test(sensitivity_view test_sensitivity_view --native-cli $<TARGET_FILE:eonopt_cli>)

eonopt_python_test(slurm_campaign test_campaign)
eonopt_python_test(calibration_blackbox test_calibration)
eonopt_python_test(structured_tet_fixture test_structured_tet)
eonopt_python_test(action_benchmark_receipt test_action_benchmark)
eonopt_python_test(owned_field_benchmark_report test_owned_field_benchmark_report)
eonopt_python_test(cardio_inverse_report test_cardio_inverse_report)
eonopt_python_test(inverse_problem test_inverse_problem)
eonopt_python_test(audit_inverse test_audit_inverse)
eonopt_python_test(closure_contracts test_closure_contracts)
eonopt_python_test(interface_adjoint test_interface_adjoint)
eonopt_python_test(interface_operator test_interface_operator)
eonopt_python_test(interface_trust test_interface_trust)
eonopt_python_test(slurm_rank_probe test_slurm_rank_probe)
eonopt_python_test(replay_optimizer test_replay_optimizer)

add_test(NAME joint_periodic_audit COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/integrations/cardio_periodic/test_audit_joint_periodic.py)
add_test(NAME joint_periodic_view COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/integrations/cardio_periodic/test_joint_periodic_view.py)
eonopt_python_test(inverse_task_controller test_inverse_task)
eonopt_python_test(inverse_task_integration test_inverse_task_integration)
eonopt_python_test(inverse_task_view test_inverse_task_view)

eonopt_python_test(profile_likelihood test_profile_likelihood)
eonopt_python_test(profile_regions test_profile_regions)
eonopt_python_test(profile_sweep test_profile_sweep)
eonopt_python_test(profile_design test_profile_design)
eonopt_python_test(profile_multilevel test_profile_multilevel)
eonopt_python_test(profile_refinement_array test_profile_refinement_array)
eonopt_python_test(profile_stability test_profile_stability)
eonopt_python_test(profile_continuation test_profile_continuation)
eonopt_python_test(profile_array test_profile_array)

eonopt_python_test(gui_view_contract test_gui_view)
eonopt_python_test(gui_view_integration test_gui_view_integration)
eonopt_python_test(gui_parameter_contract test_gui_parameters)
eonopt_python_test(gui_parameter_native test_gui_parameters_native $<TARGET_FILE:eonopt_cli>)
eonopt_python_test(gui_parameter_editor test_gui_parameter_editor)
eonopt_python_test(gui_inverse_plan test_gui_inverse_plan)
eonopt_python_test(gui_inverse_plan_integration test_gui_inverse_plan_integration)
eonopt_python_test(gui_workflow_contract test_gui_workflow)

eonopt_python_test(native_periodic_task_contract test_native_periodic_task)
eonopt_python_test(release_qualification_contract test_release_qualification)
eonopt_python_test(archive_native_conservation test_archive_native_conservation)
eonopt_python_test(qualification_replay_contract test_qualification_replay)
eonopt_python_test(unified_gui_task test_gui_task)
eonopt_python_test(persistent_sensitivity_task test_sensitivity_task $<TARGET_FILE:eonopt_cli>)

if(EONOPT_INSTALL_PYTHON_TOOLS)
  add_test(NAME workbench_layout COMMAND ${Python3_EXECUTABLE} -I -S -B
           tests/test_workbench_layout.py --manifest ${eonopt_workbench_tools})
  set_tests_properties(workbench_layout PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()
