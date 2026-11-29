from agent.types import StepRecord, TaskStatus


class ResultEvaluator:
    def evaluate(self, records: list[StepRecord], interrupted: TaskStatus | None = None) -> tuple[TaskStatus, str | None]:
        if interrupted in {TaskStatus.CANCELLED, TaskStatus.TIMEOUT}:
            return interrupted, "任务已取消" if interrupted == TaskStatus.CANCELLED else "任务执行超时"
        if not records:
            return TaskStatus.FAILED, "没有可执行的任务步骤"
        for record in records:
            if record.status == TaskStatus.SKIPPED:
                continue
            if record.status != TaskStatus.SUCCESS:
                return record.status, record.error or f"步骤 {record.step_id} 执行失败"
        return TaskStatus.SUCCESS, None
