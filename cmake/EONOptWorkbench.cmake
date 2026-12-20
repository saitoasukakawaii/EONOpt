# The installed workbench is a flat directory of sibling modules. Keep this
# allowlist independent of Python discovery, source-only fixtures and tests.
set(eonopt_workbench_tools
  # Execution, inverse problems and evidence
  tools/eonopt_run.py
  tools/solver_adapter.py
  tools/calibration.py
  tools/inverse_problem.py
  tools/inverse_task.py
  tools/inverse_task_view.py
  tools/inverse_workbench.py
  tools/interface_adjoint.py
  tools/replay_sensitivity.py
  tools/audit_inverse.py
  tools/archived_inverse_view.py
  tools/slurm_campaign.py
  tools/slurm_allocation.py
  tools/slurm_rank_probe.py
  tools/slurm_study.py

  # Sensitivity design, collection and analysis
  tools/design_receipts.py
  tools/collect_design_responses.py
  tools/sensitivity_batches.py
  tools/local_sensitivity.py
  tools/slurm_sensitivity.py
  tools/sensitivity_delivery.py
  tools/sensitivity_reference.py
  tools/sensitivity_audit.py
  tools/sensitivity_sampling.py
  tools/sensitivity_uncertainty.py
  tools/sensitivity_growth.py
  tools/sensitivity_extension.py
  tools/sensitivity_multifidelity.py
  tools/sensitivity_fidelity_report.py
  tools/sensitivity_view.py
  tools/sensitivity_workbench.py
  tools/sensitivity_task.py

  # Profile design, execution and read-only views
  tools/profile_likelihood.py
  tools/profile_array.py
  tools/profile_regions.py
  tools/profile_contours.py
  tools/profile_batches.py
  tools/profile_sweep.py
  tools/profile_report.py
  tools/profile_design.py
  tools/profile_multilevel.py
  tools/profile_refinement_array.py
  tools/profile_stability.py

  # Native evidence and qualification
  tools/native_periodic_task.py
  tools/native_periodic_audit.py
  tools/native_periodic_sample.py
  integrations/cardio_periodic/audit_joint_periodic.py
  integrations/cardio_periodic/joint_periodic_view.py
  tools/release_qualification.py
  tools/archive_native_conservation.py
  tools/qualification_replay.py

  # Workbench contracts and controllers
  tools/gui_view.py
  tools/gui_parameters.py
  tools/gui_parameter_editor.py
  tools/gui_inverse_plan.py
  tools/gui_workflow.py
  tools/gui_model_map.py
  tools/gui_task.py
  tools/gui_slurm_task.py
)
set(eonopt_workbench_docs
  docs/inverse_problem.md
  docs/inverse_task.md
  docs/inverse_task_view.md
  docs/design_receipts.md
  docs/response_collection.md
  docs/sensitivity_batches.md
  docs/local_sensitivity.md
  docs/slurm_sensitivity.md
  docs/sensitivity_delivery.md
  docs/sensitivity_audit.md
  docs/sensitivity_sampling.md
  docs/sensitivity_extension.md
  docs/sensitivity_multifidelity.md
  docs/sensitivity_view.md
  docs/sensitivity_task.md
  docs/native_joint_periodic_audit.md
  docs/joint_periodic_view.md
  docs/native_periodic_task.md
  docs/release_qualification.md
  docs/gui_view.md
  docs/gui_parameters.md
  docs/gui_parameter_editor.md
  docs/gui_inverse_plan.md
  docs/gui_workflow.md
  docs/gui_task.md
)
install(FILES ${eonopt_workbench_tools} DESTINATION "${CMAKE_INSTALL_DATADIR}/eonopt/tools")
install(FILES ${eonopt_workbench_docs} DESTINATION "${CMAKE_INSTALL_DATADIR}/eonopt/docs")
