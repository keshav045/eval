"""Align evaluation field lengths and indexes with the application schema."""

from alembic import op
import sqlalchemy as sa


revision = "20261206_0003"
down_revision = "20261206_0002"
branch_labels = None
depends_on = None


def _align_legacy_unique_index(table: str, column: str, index_name: str) -> None:
    if op.get_context().as_sql:
        return  # Fresh SQL generated from revisions 0001 and 0002 already has the constraint.

    inspector = sa.inspect(op.get_bind())
    if not any(index["name"] == index_name and index["unique"] for index in inspector.get_indexes(table)):
        return

    constraints = inspector.get_unique_constraints(table)
    if not any(constraint["column_names"] == [column] for constraint in constraints):
        with op.batch_alter_table(table) as batch:
            batch.create_unique_constraint(f"uq_{table}_{column}", [column])
    op.drop_index(index_name, table_name=table)
    op.create_index(index_name, table, [column])


def upgrade() -> None:
    _align_legacy_unique_index("api_keys", "key_hash", "ix_api_keys_key_hash")
    _align_legacy_unique_index("users", "email", "ix_users_email")
    _align_legacy_unique_index("user_sessions", "token_hash", "ix_user_sessions_token_hash")

    with op.batch_alter_table("evaluation_runs") as batch:
        batch.alter_column("dataset_version", existing_type=sa.String(64), type_=sa.String(128), existing_nullable=False)
    with op.batch_alter_table("evaluation_results") as batch:
        batch.alter_column("case_id", existing_type=sa.String(64), type_=sa.String(128), existing_nullable=False)
        batch.alter_column("category", existing_type=sa.String(64), type_=sa.String(128), existing_nullable=False)

    op.create_index("ix_approvals_application_id", "approvals", ["application_id"], if_not_exists=True)
    op.create_index("ix_approvals_tenant_id", "approvals", ["tenant_id"], if_not_exists=True)
    op.create_index("ix_evaluation_runs_application_id", "evaluation_runs", ["application_id"], if_not_exists=True)


def downgrade() -> None:
    op.drop_index("ix_evaluation_runs_application_id", table_name="evaluation_runs")
    op.drop_index("ix_approvals_tenant_id", table_name="approvals")
    op.drop_index("ix_approvals_application_id", table_name="approvals")

    with op.batch_alter_table("evaluation_results") as batch:
        batch.alter_column("category", existing_type=sa.String(128), type_=sa.String(64), existing_nullable=False)
        batch.alter_column("case_id", existing_type=sa.String(128), type_=sa.String(64), existing_nullable=False)
    with op.batch_alter_table("evaluation_runs") as batch:
        batch.alter_column("dataset_version", existing_type=sa.String(128), type_=sa.String(64), existing_nullable=False)
