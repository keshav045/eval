"""Create pipeline trace storage and adopt tables created by earlier local startups."""

from alembic import op
import sqlalchemy as sa


revision = "20261212_0004"
down_revision = "20261206_0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    tables = set() if op.get_context().as_sql else set(sa.inspect(op.get_bind()).get_table_names())
    if "pipeline_traces" not in tables:
        op.create_table(
            "pipeline_traces",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("tenant_id", sa.String(64), sa.ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False),
            sa.Column("application_id", sa.String(64), sa.ForeignKey("applications.id", ondelete="CASCADE"), nullable=False),
            sa.Column("user_id", sa.String(64), nullable=False),
            sa.Column("name", sa.String(128), nullable=False),
            sa.Column("source", sa.String(32), nullable=False),
            sa.Column("status", sa.String(32), nullable=False),
            sa.Column("input_summary", sa.Text),
            sa.Column("output_summary", sa.Text),
            sa.Column("metadata_json", sa.JSON, nullable=False),
            sa.Column("total_latency_ms", sa.Float, nullable=False),
            sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("finished_at", sa.DateTime(timezone=True)),
        )
        op.create_index("ix_pipeline_traces_tenant_id", "pipeline_traces", ["tenant_id"])
        op.create_index("ix_pipeline_traces_application_id", "pipeline_traces", ["application_id"])
        op.create_index("ix_pipeline_traces_tenant_app_time", "pipeline_traces", ["tenant_id", "application_id", "started_at"])

    if "pipeline_steps" not in tables:
        op.create_table(
            "pipeline_steps",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("trace_id", sa.String(64), sa.ForeignKey("pipeline_traces.id", ondelete="CASCADE"), nullable=False),
            sa.Column("step_order", sa.Integer, nullable=False),
            sa.Column("parent_step_id", sa.String(64)),
            sa.Column("stage", sa.String(64), nullable=False),
            sa.Column("name", sa.String(128), nullable=False),
            sa.Column("status", sa.String(32), nullable=False),
            sa.Column("next_step", sa.String(128)),
            sa.Column("input_summary", sa.Text),
            sa.Column("output_summary", sa.Text),
            sa.Column("metrics_json", sa.JSON, nullable=False),
            sa.Column("error_message", sa.Text),
            sa.Column("latency_ms", sa.Float),
            sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("finished_at", sa.DateTime(timezone=True)),
        )
        op.create_index("ix_pipeline_steps_trace_id", "pipeline_steps", ["trace_id"])
        op.create_index("ix_pipeline_steps_trace_order", "pipeline_steps", ["trace_id", "step_order"])
    elif "parent_step_id" not in {col["name"] for col in sa.inspect(op.get_bind()).get_columns("pipeline_steps")}:
        op.add_column("pipeline_steps", sa.Column("parent_step_id", sa.String(64)))


def downgrade() -> None:
    op.drop_table("pipeline_steps")
    op.drop_table("pipeline_traces")
