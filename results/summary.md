**15 passed, 0 failed, 0 skipped.** These tests need no API key: they check the agent graphs, tools, API routes and report.

| Area | Test | Result |
|---|---|---|
| phase3_orchestration | `test_pipeline_graph_compiles_with_7_nodes` | passed |
| phase3_orchestration | `test_mcp_server_registers_10_tools` | passed |
| phase3_orchestration | `test_mcp_client_call_tool_fallback` | passed |
| phase3_orchestration | `test_fastapi_invoice_router_has_5_endpoints` | passed |
| phase3_orchestration | `test_main_app_mounts_both_routers` | passed |
| phase3_orchestration | `test_report_node_generates_html_with_6_sections` | passed |
| phase3_orchestration | `test_validator_nodes_use_mcp_client_wrappers` | passed |
| phase4_rag_pipeline | `test_vectorstore_singleton_returns_chroma_instance` | passed |
| phase4_rag_pipeline | `test_rag_graph_compiles_with_4_nodes_and_conditional_edge` | passed |
| phase4_rag_pipeline | `test_rag_query_endpoint_exists_on_fastapi_app` | passed |
| phase4_rag_pipeline | `test_mcp_server_has_real_rag_tool_implementations` | passed |
| TestEndToEnd | `test_health` | passed |
| TestEndToEnd | `test_erp_endpoints` | passed |
| benchmark | `test_own_checks_see_only_price_and_quantity` | passed |
| benchmark | `test_pipeline_adapter_with_a_stand_in_model` | passed |
