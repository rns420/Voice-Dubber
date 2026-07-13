import { Router, type IRouter } from "express";
import healthRouter from "./health";
import { jobsRouter } from "./jobs";
import { voicesRouter } from "./voices";

const router: IRouter = Router();

router.use(healthRouter);
router.use("/jobs", jobsRouter);
router.use("/voices", voicesRouter);

export default router;
