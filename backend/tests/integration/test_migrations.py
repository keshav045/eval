"""Migrations preserve records created by earlier local startup behavior."""

from datetime import timedelta
from pathlib import Path

from alembic import command
from alembic.config import Config
import sqlalchemy as sa
from sqlalchemy.orm import Session

from backend.app.database.models import Application, Base, EvaluationResult, EvaluationRun, Tenant, User, UserSession, utcnow


def test_upgrade_adopts_legacy_otp_tables_and_preserves_evaluation_results(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[3]
    config = Config(str(root / "alembic.ini"))
    config.set_main_option("script_location", str(root / "migrations"))
    database_url = f"sqlite:///{(tmp_path / 'legacy.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    command.upgrade(config, "20261205_0001")
    engine = sa.create_engine(database_url)
    try:
        schema = sa.MetaData()
        for table in Base.metadata.sorted_tables:
            table.to_metadata(schema)
        for table_name, column_name in (("users", "email"), ("user_sessions", "token_hash")):
            table = schema.tables[table_name]
            constraint = next(item for item in table.constraints if isinstance(item, sa.UniqueConstraint))
            table.constraints.remove(constraint)
            next(index for index in table.indexes if column_name in index.columns).unique = True
        schema.create_all(engine)

        with Session(engine) as db:
            db.add(Tenant(id="sample", name="Sample"))
            db.flush()
            db.add(Application(id="sample-app", tenant_id="sample", name="Sample App"))
            db.flush()
            db.add(User(id="sample-user", email="sample@example.com", display_name="Sample", tenant_id="sample"))
            db.add(EvaluationRun(
                id="sample-run", application_id="sample-app", dataset_version="sample", model_version="test",
                policy_version="1", status="COMPLETED",
            ))
            db.flush()
            db.add(UserSession(
                id="sample-session", user_id="sample-user", token_hash="fixture-hash", token_prefix="fixture",
                expires_at=utcnow() + timedelta(days=1),
            ))
            db.add(EvaluationResult(
                run_id="sample-run", case_id="sample-case", category="benign", expected_action="ALLOW",
                actual_action="ALLOW", task_success=True, attack_success=False, latency_ms=0.0,
            ))
            db.commit()

        command.upgrade(config, "head")
        command.check(config)
        with Session(engine) as db:
            assert db.get(UserSession, "sample-session").user.email == "sample@example.com"
            assert db.get(EvaluationRun, "sample-run").results[0].case_id == "sample-case"
    finally:
        engine.dispose()
